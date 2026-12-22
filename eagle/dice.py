"""DICE (Draw-Informed Candidate Selection) for the dynamic draft trees of EAGLE-2 and EAGLE-3.

At temperature T > 0 the target's token at output position j is the Gumbel-max sample
    y_j = argmax_v ( log p_j(v | prefix) + g_j(v) ),     p_j = softmax(processed_logits_j)
where g_j is a vector of i.i.d. Gumbel(0, 1) draws that is fixed before decoding (a function of (seed, key, j)).
Verifying a draft tree with this rule reproduces autoregressive Gumbel-max sampling token for token, whatever the
tree is.  The tree may therefore read the draws.  DICE replaces the draft score log q(v) of a child at output
position j by
    log softmax_v( (alpha * log q(v) + T * g_j(v)) / sigma )
with two scales (alpha, sigma) that are fixed per target / drafter pair.  Each g_j is consumed
by exactly one emitted token, and rows read by the drafter but not consumed are read again for the same position
in the next round.

Nothing in this file is used unless EaModel.eagenerate_gumbel / EaModel.naivegenerate_gumbel are called.
"""
import torch


class GumbelDraws:
    """Pre-drawn Gumbel(0, 1) draws, one row per output position j = 0..rows-1.

    Row j is only ever used for the token at output position j.  The tensor shape is fixed (rows, vocab) for every
    run, so G[j] depends only on (seed, key, j)."""

    def __init__(self, seed: int, key: int, vocab: int, rows: int = 1024, device="cuda"):
        s = (int(seed) * 1_000_003 + int(key) * 7919 + 17) % (2 ** 62)
        gen = torch.Generator(device=device)
        gen.manual_seed(s)
        u = torch.rand((rows, vocab), generator=gen, device=device, dtype=torch.float32)
        u.clamp_(min=1e-30, max=1.0 - 2 ** -24)
        self.G = -torch.log(-torch.log(u))
        self.rows = rows
        self.vocab = vocab

    def rows_from(self, start: int, n: int) -> torch.Tensor:
        assert start + n <= self.rows, f"draw buffer too small: need rows up to {start + n}, have {self.rows}"
        return self.G[start:start + n]


def processed_logits(logits: torch.Tensor, logits_processor) -> torch.Tensor:
    """Same logits processing as EAGLE's sampler (temperature, top-p), in fp32."""
    x = logits.float()
    if logits_processor is not None and len(logits_processor) > 0:
        shp = x.shape
        x = logits_processor(None, x.reshape(-1, shp[-1])).reshape(shp)
    return x


def gumbel_argmax(logits_row: torch.Tensor, g_row: torch.Tensor, logits_processor) -> torch.Tensor:
    """y = argmax(processed_logits + g) for one position."""
    return torch.argmax(processed_logits(logits_row, logits_processor) + g_row, dim=-1)


def evaluate_posterior_gumbel(logits, candidates, draws: GumbelDraws, root_pos: int, logits_processor):
    """Tree verification with the Gumbel-max rule.

    logits[i, d]  : target logits at the d-th node of root-to-leaf path i (d = 0 is the root), i.e. the
                    distribution of the token at output position root_pos + 1 + d.
    candidates[i] : tokens on path i (candidates[i, 0] = root, -1 = padding).
    Walking the tree from the root, the target's token at depth d + 1 is y[i, d] = argmax(lp + g_{root_pos+1+d});
    we descend while a child equals it.  Returns (best path, number of accepted draft tokens, bonus token)."""
    n, L, V = logits.shape
    g = draws.rows_from(root_pos + 1, L)                       # [L, V]
    y = torch.argmax(processed_logits(logits, logits_processor) + g[None], dim=-1)   # [n, L]
    posterior_mask = (candidates[:, 1:].to(y.device) == y[:, :-1]).int()
    acc = torch.cumprod(posterior_mask, dim=1).sum(dim=1)
    accept_length = acc.max()
    best = torch.argmax(acc).to(torch.long) if accept_length > 0 else torch.tensor(0, dtype=torch.long, device=y.device)
    bonus = y[best, accept_length]
    return best, accept_length, bonus


# ---------------------------------------------------------------- the DICE score of a draft node's children
class DiceScale:
    """The two fixed scales of the DICE score, given as the multipliers a = alpha / sigma of log q and b = 1 / sigma
    of T g: a and b * T as 0-d float32 tensors per device."""

    def __init__(self, a: float, b: float, T: float):
        self.a, self.b, self.T, self._t = float(a), float(b), float(T), {}

    def get(self, dev):
        if dev not in self._t:
            self._t[dev] = (torch.tensor(self.a, dtype=torch.float32, device=dev),
                            torch.tensor(self.b, dtype=torch.float32, device=dev).mul_(self.T))
        return self._t[dev]


def attach_dice(ea_layer, scale, draws, input_len):
    """Attach DICE to an EAGLE draft head (cnets.Model / cnets1.Model), or clear it (scale=None)."""
    ea_layer.dice = scale
    ea_layer.dice_draws = draws
    ea_layer.dice_input_len = input_len


def draft_draw_row(ea_layer, out_pos: int) -> torch.Tensor:
    """Draws of output position out_pos, mapped to the draft head's vocabulary."""
    g = ea_layer.dice_draws.rows_from(out_pos, 1)[0]
    if hasattr(ea_layer, "d2t") and getattr(ea_layer.config, "draft_vocab_size", None) not in (None, ea_layer.config.vocab_size):
        if getattr(ea_layer, "_dice_tid", None) is None or ea_layer._dice_tid.device != g.device:
            ar = torch.arange(ea_layer.d2t.shape[0], device=ea_layer.d2t.device)
            ea_layer._dice_tid = (ar + ea_layer.d2t).to(g.device)
        g = g[ea_layer._dice_tid]
    return g


def dice_logp(ea_layer, draft_logits: torch.Tensor, out_pos: int) -> torch.Tensor:
    """Normalised log-scores over the draft vocabulary that replace log q(v) in EAGLE's dynamic tree:
    log_softmax(a log_softmax(draft_logits) + b T g), g = the draws of the children's output position out_pos.
    They are <= 0, so cumulative path scores decrease along a path and EAGLE's global top-`total_token`
    reranking still yields a valid tree (parents before children)."""
    g = draft_draw_row(ea_layer, out_pos)
    a_t, bT_t = ea_layer.dice.get(draft_logits.device)
    x = torch.log_softmax(draft_logits, -1, dtype=torch.float32).mul_(a_t)
    return torch.log_softmax(x.addcmul_(g, bT_t), -1)
