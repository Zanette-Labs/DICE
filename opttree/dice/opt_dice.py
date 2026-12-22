"""
DICE (Draw-Informed Candidate Selection) for OPT-Tree with a standalone autoregressive drafter (opt_classic).

DICE keeps the tree search of OPT-Tree and replaces the child scores the search is fed.  This file is added to
OPT-Tree's opt_classic package; model.py, utils.py and kv_cache.py are used as they are.

Every request has a seed s.  Token positions are absolute and 0-based over prompt + generated tokens.
g(s, p, v) is the Gumbel(0, 1) draw of request s for token v at position p (gumbel_hash.py, a pure function of
(s, p, v)), so the drafter can read the draws the target will use at any future position.

* Sampling (verify_gumbel, and the first token after the prompt).  For a tree node x at absolute position pos(x), the
  target's token for position pos(x) + 1 is y_x = argmax_v(logits_x[v] / T + g(s, pos(x) + 1, v)) (T == 0: argmax).
  The accepted path is the root walk of OPT-Tree's verify (siblings carry distinct tokens, so it is unique) and the
  bonus token is y of the deepest accepted node.
* Draft scores (DiceSPModel.draft).  OPT-Tree feeds tree.update() the draft distribution q_x = softmax(d_x) of every
  node x in the last layer (d_x = draft logits); the tree keeps path products of these scores, and its stopping rule
  and final top-n selection use them.  DICE feeds
      r_x = softmax_v((alpha * d_x(v) + T * g(s, pos(x) + 1, v)) / sigma)
  instead, with the draws looked up at the children's own absolute position (all nodes of one tree layer share it).
  Everything else (top-n per layer, stopping with the threshold, max_depth, final top-n) is OPT-Tree's Tree, unchanged.
  alpha and sigma are two fixed scalars per target / drafter pair.
* mode "baseline" routes forward() and draft() to the unmodified SPModel methods (use it with OPT-Tree's own
  utils.verify).
"""

import torch

from .gumbel_hash import gumbel_rows  # gumbel_rows(seed [n] int64, pos [n] int64, V) -> [n, V] float32
from .model import SPModel
from .tree import Tree


class DrawTable:
    """g(seed, p, :) for absolute positions p, computed once per request in chunks (pure function, no RNG state)."""

    def __init__(self, seed, vocab, device, start, n, chunk=32):
        self.seed, self.V, self.device, self.chunk = int(seed), int(vocab), device, chunk
        self.start = int(start)
        self.G = self._compute(self.start, int(n))

    def _compute(self, start, n):
        out = torch.empty(n, self.V, dtype=torch.float32, device=self.device)
        for i in range(0, n, self.chunk):
            pos = torch.arange(start + i, start + min(n, i + self.chunk), device=self.device, dtype=torch.int64)
            out[i : i + pos.numel()] = gumbel_rows(torch.full_like(pos, self.seed), pos, self.V)
        return out

    def row_scaled(self, p, c):
        """c * g(seed, p, :) as a [1, V] view; the scaled table is built once per (table, c) (one fewer kernel per call)."""
        key = (id(self.G), self.G.shape[0], float(c))
        if getattr(self, "_skey", None) != key:
            self._S, self._skey = self.G * float(c), key
        i = int(p) - self.start
        if i < 0 or i >= self._S.shape[0]:
            return self.rows(torch.tensor([int(p)])) * float(c)
        return self._S[i : i + 1]

    def row(self, p):
        """g(seed, p, :) as a [1, V] view for a Python int position (no device sync)."""
        i = int(p) - self.start
        if i < 0 or i >= self.G.shape[0]:
            return self.rows(torch.tensor([int(p)]))
        return self.G[i : i + 1]

    def rows_nosync(self, pos):
        """Rows for a device tensor of positions without a host sync.  The table is sized at set_request to cover every
        position a turn can reach (prompt_len .. prompt_len + n_new + max_depth + margin)."""
        idx = (pos.to(torch.int64) - self.start).clamp_(0, self.G.shape[0] - 1)
        return self.G.index_select(0, idx.to(self.G.device))

    def rows(self, pos):
        pos = torch.as_tensor(pos, device=self.device)
        idx = pos.to(torch.int64) - self.start
        lo, hi = int(idx.min()), int(idx.max())
        if lo < 0:
            self.G = torch.cat([self._compute(self.start + lo, -lo), self.G])
            self.start += lo
            idx = idx - lo
            hi -= lo
        if hi >= self.G.shape[0]:
            self.G = torch.cat([self.G, self._compute(self.start + self.G.shape[0], hi + 1 - self.G.shape[0] + 64)])
        return self.G[idx]


def gumbel_choice(logits, pos_next, draws, temperature):
    """y = argmax_v(logits / T + g(s, pos_next, v)) per row (T == 0 -> plain argmax).
    pos_next: Python int (one row) or a device tensor of positions (looked up without a host sync)."""
    sc = logits.float()
    if temperature > 0:
        g = draws.row(pos_next) if isinstance(pos_next, int) else draws.rows_nosync(pos_next)
        sc = sc / temperature + g.to(sc.device)
    return sc.argmax(dim=-1)


class DiceSPModel(SPModel):
    """mode "baseline": OPT-Tree's own forward / draft.  mode "dice": Gumbel-max sampling and DICE child scores."""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.mode = "baseline"
        self.dice = None        # (alpha / sigma, 1 / sigma): the weights of the draft logits and of T * g in the score
        self.draws = None
        self.temperature = 0.0
        self.seed = None

    def set_mode(self, mode, alpha=None, sigma=None):
        assert mode in ("baseline", "dice")
        assert (mode == "dice") == (alpha is not None and sigma is not None)
        self.mode = mode
        self.dice = (alpha / sigma, 1.0 / sigma) if mode == "dice" else None

    def set_request(self, seed, temperature, prefix_len, n_new, vocab):
        """Tabulate the draws of one request: positions prefix_len .. prefix_len + n_new + margin."""
        self.seed, self.temperature = int(seed), float(temperature)
        dev = self.base_model.lm_head.weight.device
        self.draws = DrawTable(seed, vocab, dev, start=prefix_len, n=n_new + 96)

    # ------------------------------------------------------------------ prefill (first token)
    def forward(self, input_ids=None, attention_mask=None, tree_attention_mask=None, labels=None, past_key_values=None,
                output_orig=False, position_ids=None, init=True, nodes=None, threshold=None, max_depth=None,
                logits_processor=None):
        if self.mode == "baseline" or not init:
            return super().forward(input_ids=input_ids, attention_mask=attention_mask, tree_attention_mask=tree_attention_mask,
                                   labels=labels, past_key_values=past_key_values, output_orig=output_orig,
                                   position_ids=position_ids, init=init, nodes=nodes, threshold=threshold,
                                   max_depth=max_depth, logits_processor=logits_processor)
        with torch.inference_mode():
            outputs = self.base_model.model(input_ids=input_ids, attention_mask=attention_mask,
                                            tree_attention_mask=tree_attention_mask, past_key_values=past_key_values,
                                            position_ids=position_ids)
            orig = self.base_model.lm_head(outputs[0])
        # first new token sits at absolute position len(prompt)
        token = gumbel_choice(orig[:, -1], int(input_ids.shape[1]), self.draws, self.temperature)
        token = token[None]  # [1, 1]
        input_ids = torch.cat((input_ids, token.to(input_ids.device)), dim=1)
        input_ids, position_ids, tree_attention_mask, parent = self.draft(input_ids, nodes, threshold, max_depth)
        return input_ids, position_ids, tree_attention_mask, token, parent

    # ------------------------------------------------------------------ drafting
    def _scores(self, logits, child_pos):
        """DICE child distribution r fed to tree.update, for the children at absolute position child_pos."""
        a, b = self.dice
        # softmax((alpha * log q + T g) / sigma) == softmax((alpha * logits + T g) / sigma): log q differs from the
        # logits by a per-row constant, which softmax drops.
        gs = self.draws.row_scaled(child_pos, b * self.temperature).to(logits.device)  # [1, V], one position per layer
        return torch.softmax(torch.add(gs, logits, alpha=a), dim=-1)  # fp32 (gs) + a * half-precision logits -> fp32

    @torch.no_grad()
    def draft(self, input_ids, nodes, threshold, max_depth, print_time=False):
        """SPModel.draft with tree.update(softmax(logits)) replaced by tree.update(self._scores(...)); else identical."""
        if self.mode == "baseline":
            return super().draft(input_ids, nodes, threshold, max_depth, print_time=print_time)
        len_posi = input_ids.shape[1] - 1  # absolute position of the root token

        if hasattr(self, "draft_stable_kv") and self.draft_stable_kv is not None:
            kv_len = self.draft_stable_kv[0][0].shape[2]
            draft_outputs = self.draft_model.model(
                input_ids=input_ids[:, kv_len:].to(self.draft_model.model.embed_tokens.weight.device),
                past_key_values=self.draft_stable_kv, return_kv=True, is_draft=True)
        else:
            draft_outputs = self.draft_model.model(
                input_ids=input_ids.to(self.draft_model.model.embed_tokens.weight.device), return_kv=True, is_draft=True)

        self.draft_stable_kv = draft_outputs[1]
        past_key_values = self.draft_stable_kv
        init_len = past_key_values[0][0].size(2)
        last_hidden = draft_outputs[0][:, -1]
        last_headout = self.draft_model.lm_head(last_hidden)

        tree = Tree(nodes, last_hidden.device, threshold, max_depth)
        logits = last_headout.unsqueeze(0)
        while True:
            # children of the nodes in `logits` form tree layer `tree.depth`, at absolute position len_posi + 1 + depth
            tree_output = tree.update(self._scores(logits.to(last_hidden.device), len_posi + 1 + tree.depth))
            input_ids = tree_output["input_ids"].unsqueeze(0)
            position_ids = tree_output["position_ids"] + len_posi
            if tree_output["is_final"]:
                break
            tree_attention_mask_with_kv = self.process_tree_mask(tree_output["attention_mask"], init_len)
            draft_outputs = self.draft_model.model(input_ids=input_ids, position_ids=position_ids,
                                                   past_key_values=past_key_values,
                                                   tree_attention_mask=tree_attention_mask_with_kv,
                                                   return_kv=True, is_draft=True)
            past_key_values = draft_outputs[1]
            last_hidden = draft_outputs[0]
            logits = self.draft_model.lm_head(last_hidden)

        return input_ids, position_ids, tree_output["attention_mask"], tree_output["parent_last"]


def verify_gumbel(input_ids, logits, draft, position_ids, tree_attention_mask, past_key_values_data, current_length_data,
                  parent, model, nodes, threshold, max_depth, logits_processor=None):
    """utils.verify with the per-row torch.multinomial target sample replaced by the Gumbel-max choice
    y_j = argmax(logits_j / T + g(s, pos_j + 1)); the rest (path walk, KV compaction, next draft) is verbatim."""
    next = gumbel_choice(logits[0], position_ids + 1, model.draws, model.temperature).view(1, -1)
    next = next.to(draft.device)

    parent = torch.where(parent == torch.arange(parent.size(0), device=parent.device), -1, parent)
    parent = torch.cat([torch.tensor([0], device=parent.device), parent + 1], dim=-1).to(draft.device)

    correct = torch.where(draft[0] != next[0][parent], 0, torch.ones(draft.size(1), device=draft.device))
    correct[0] = 1
    last_sum = torch.sum(correct)
    while True:
        correct = torch.where(correct[parent] == 0, 0, correct)
        if torch.sum(correct) == last_sum:
            break
        else:
            last_sum = torch.sum(correct)

    id = torch.argmax(correct * position_ids)
    best_candidate = []
    best_candidate_id = []
    max_id = id
    parent[0] = -1
    while id != -1:
        best_candidate.append(draft[0][id].item())
        best_candidate_id.append(id)
        id = parent[id].item()

    best_candidate.reverse()
    best_candidate_id.reverse()

    next_token = next[0][max_id].unsqueeze(0).unsqueeze(0)
    accept_length = len(best_candidate) - 1

    start = current_length_data[0].item() - draft.size(1)
    select_indices = torch.tensor(best_candidate_id) + start

    for data in past_key_values_data:
        tgt = data[..., select_indices.to(data.device), :]
        dst = data[..., start: start + tgt.shape[-2], :]
        dst.copy_(tgt, non_blocking=True)

    current_length_data.fill_(start + tgt.shape[-2])

    input_ids = torch.cat([input_ids, torch.tensor(best_candidate, device=input_ids.device).unsqueeze(0)], dim=-1)
    next_draft, next_position_ids, next_tree_attention_mask, parent = model.draft(
        torch.cat((input_ids, next_token.to(input_ids.device)), dim=1), nodes, threshold, max_depth)

    next_draft = torch.cat([next_token, next_draft], dim=-1)
    next_position_ids = torch.cat([torch.tensor([next_position_ids[0] - 1], device=next_position_ids.device), next_position_ids], dim=-1)
    next_tree_attention_mask = torch.cat(
        [torch.zeros(1, next_tree_attention_mask.size(1), dtype=next_tree_attention_mask.dtype, device=next_tree_attention_mask.device), next_tree_attention_mask],
        dim=0)
    next_tree_attention_mask = torch.cat(
        [torch.ones(next_tree_attention_mask.size(0), 1, dtype=next_tree_attention_mask.dtype, device=next_tree_attention_mask.device), next_tree_attention_mask],
        dim=1)

    return input_ids, best_candidate, accept_length, next_draft, next_position_ids, next_tree_attention_mask, parent
