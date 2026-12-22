"""DICE (Draw-Informed Candidate Selection) for SGLang's native EAGLE worker (spec v2), which also serves the multi-token
prediction (MTP) modules of a target.  Written for the SGLang build that ships with EAGLE-4 0.1.4
(sglang 0.5.23.dev252+eagle.9) and applied at import time: site/sitecustomize.py loads this module in every process of a
server started with DICE_MTP=1 and calls install(), which wraps a few functions of SGLang once their modules are loaded.

  sampling     : the target's token at absolute position p of request r is argmax_v(logits / T + g(seed_r, p, v))
                 (kernels.gumbel_argmax), with g a Gumbel(0, 1) draw that is a pure function of the request's seed, the
                 position and the token.  This is a sample of softmax(logits / T).  Plain decoding and the first token
                 of a speculative run use the same rule.
  verification : every node of the draft tree gets the target's token by the same rule, and SGLang's greedy tree walk
                 accepts the path that follows these tokens.
  drafting     : the children of a node are scored by softmax(a log q + b T g(seed, p_child, .)), q the draft's
                 probabilities (kernels.dice_child_probs).  In the paper's notation softmax((alpha d + T g) / sigma),
                 a = alpha / sigma and b = 1 / sigma.

Environment:
  DICE_MTP=1     turn the patch on (read by site/sitecustomize.py)
  DICE_A, DICE_B the score parameters a and b (floats, default 1)

Seeds: one int64 per request slot (req_pool_idx), set when the request enters a batch: its sampling_seed when given,
else a hash of its rid.  Positions are absolute token positions (prompt included).  Everything added runs on the GPU
with static shapes, inside the draft's CUDA graph and without host synchronisation."""
import importlib.abc
import importlib.util
import math
import os
import sys
import zlib

import torch

SLOTS = 65536                                   # size of the seed table
A0 = float(os.environ.get("DICE_A", "1"))       # score parameters (a, b)
B0 = float(os.environ.get("DICE_B", "1"))


class _State:
    seed = None              # int64 [SLOTS] seed of the request in each slot
    a_t = bT_t = None        # 0-d float32 (a, b * T)
    log_b = None             # 0-d float64 log b
    hot = None               # int64 [Vd] draft id -> target id (None: shared vocabulary)
    ready = False            # the draft worker's buffers are set up
    ctx = None               # drafting context {seeds [rows], pos (children's positions)}
    T_set = False


ST = _State()


def _dev():
    return torch.device("cuda", torch.cuda.current_device())


def _ensure():
    if ST.seed is None:
        d = _dev()
        ST.seed = torch.zeros(SLOTS, dtype=torch.int64, device=d)
        ST.a_t = torch.full((), A0, dtype=torch.float32, device=d)
        ST.bT_t = torch.full((), B0, dtype=torch.float32, device=d)
        ST.log_b = torch.tensor(math.log(B0), dtype=torch.float64, device=d)


def _set_T(temperatures):
    """Reads the sampling temperature from the first sampled batch."""
    if not ST.T_set:
        ST.T_set = True
        T = float(temperatures.view(-1)[0])
        ST.bT_t.fill_(T * float(ST.log_b.exp()))


def _require_untruncated(si):
    if (getattr(si, "need_top_p_sampling", False) or getattr(si, "need_top_k_sampling", False)
            or getattr(si, "need_min_p_sampling", False)):
        raise ValueError("DICE_MTP=1 samples from softmax(logits / T): send top_p = 1, no top_k and min_p = 0")


def _req_seed(req):
    s = getattr(req.sampling_params, "sampling_seed", None)
    return int(s) if s is not None else zlib.crc32(str(req.rid).encode()) * 2654435761 % (1 << 62)


# ------------------------------------------------------------------ patches
def _kernels():
    """kernels.py of this directory, loaded by path as dice_kernels."""
    if "dice_kernels" not in sys.modules:
        p = os.path.join(os.path.dirname(os.path.abspath(__file__)), "kernels.py")
        spec = importlib.util.spec_from_file_location("dice_kernels", p)
        m = importlib.util.module_from_spec(spec)
        sys.modules["dice_kernels"] = m
        spec.loader.exec_module(m)
    return sys.modules["dice_kernels"]


def _patch_sampler():
    """Seeds and the Gumbel-max sampler: run when sglang.srt.model_executor.model_runner has been imported."""
    from sglang.srt.managers import schedule_batch as sb
    from sglang.srt.model_executor import model_runner as mr
    gumbel_argmax = _kernels().gumbel_argmax

    # --- seeds: written when a request enters a batch
    orig_prep = sb.ScheduleBatch.prepare_for_extend

    def prepare_for_extend(self):
        out = orig_prep(self)
        _ensure()
        rpi = getattr(self, "req_pool_indices", None)
        if rpi is not None and rpi.numel() == len(self.reqs) and len(self.reqs):
            ST.seed[rpi.to(ST.seed.device, torch.int64)] = torch.tensor(
                [_req_seed(r) for r in self.reqs], dtype=torch.int64).to(ST.seed.device, non_blocking=True)
        return out
    sb.ScheduleBatch.prepare_for_extend = prepare_for_extend

    # --- Gumbel-max sampler (plain decoding and the first token of a speculative run)
    orig_sample = mr.ModelRunner.sample

    def sample(self, logits_output, forward_batch):
        si = forward_batch.sampling_info
        if si is None or si.is_all_greedy or forward_batch.forward_mode.is_idle():
            return orig_sample(self, logits_output, forward_batch)
        _require_untruncated(si)
        _ensure(); _set_T(si.temperatures)
        logits_output.auxiliary_device_output = None
        self._preprocess_logits(logits_output, si)
        # the sampled token's position: (decode) the input's position + 1, (prefill) the prompt length
        pos = forward_batch.positions if forward_batch.forward_mode.is_decode() else forward_batch.seq_lens - 1
        ids = gumbel_argmax(logits_output.next_token_logits, si.temperatures, ST.seed, pos,
                            pos_off=1, rpi=forward_batch.req_pool_indices, temps=True).to(torch.int32)
        self.ngram_embedding_manager.update_after_decode(next_token_ids=ids, forward_batch=forward_batch)
        return ids
    mr.ModelRunner.sample = sample


def _patch_spec():
    """Verification and drafting: run when sglang.srt.speculative.eagle_worker_v2 has been imported."""
    from sglang.srt.speculative import eagle_utils as eu
    from sglang.srt.speculative import eagle_worker_common as ewc
    from sglang.srt.speculative import eagle_worker_v2 as ew2
    k = _kernels()
    gumbel_argmax, dice_child_probs = k.gumbel_argmax, k.dice_child_probs

    # --- tree verification on the request's draws
    orig_eagle_sample = ewc.eagle_sample

    def dice_eagle_sample(verify_input, batch, logits_output, grammar_mask=None, uno_target_max_top_k=None, **kw):
        si = batch.sampling_info
        if (si.is_all_greedy or batch.forward_mode.is_idle() or getattr(logits_output, "next_token_ids", None) is not None
                or logits_output.next_token_logits is None):
            return orig_eagle_sample(verify_input, batch, logits_output, grammar_mask, uno_target_max_top_k, **kw)
        _require_untruncated(si)
        from sglang.srt.sampling.penaltylib.repetition_penalty import apply_scaling_penalties
        bs, N = len(batch.seq_lens), verify_input.draft_token_num
        logits = logits_output.next_token_logits
        if si.acc_additive_penalties is not None:
            logits.add_(torch.repeat_interleave(si.acc_additive_penalties, N, dim=0))
        if si.acc_scaling_penalties is not None:
            apply_scaling_penalties(logits, torch.repeat_interleave(si.acc_scaling_penalties, N, dim=0))
        if si.logit_bias is not None:
            logits.add_(torch.repeat_interleave(si.logit_bias, N, dim=0))
        if grammar_mask is not None:
            grammar_mask.apply(logits)
        dev = logits.device
        _ensure(); _set_T(si.temperatures)
        candidates = verify_input.draft_token.reshape(bs, N)
        predict = torch.zeros(logits.shape[0], dtype=torch.int32, device=dev)
        accept_index = torch.full((bs, verify_input.max_tree_depth), -1, dtype=torch.int32, device=dev)
        num_correct = torch.empty((bs,), dtype=torch.int32, device=dev)
        # every node's target token, at the node's children's position (positions + 1)
        target_predict = gumbel_argmax(logits, si.temperatures, ST.seed, verify_input.positions, group=N, pos_off=1,
                                       rpi=batch.req_pool_indices, temps=True).reshape(bs, N)
        predict, accept_index, num_correct = eu.verify_tree_greedy_func(
            predicts=predict, accept_index=accept_index, accept_token_num=num_correct, candidates=candidates,
            retrieve_index=verify_input.retrieve_index, retrieve_next_token=verify_input.retrieve_next_token,
            retrieve_next_sibling=verify_input.retrieve_next_sibling, target_predict=target_predict,
            topk=verify_input.tree_topk)
        from sglang.srt.layers.dp_attention import is_dp_attention_enabled
        from sglang.srt.runtime_context import get_parallel
        tp = get_parallel().attn_tp_group if is_dp_attention_enabled() else get_parallel().tp_group
        if tp.world_size > 1:
            tp.broadcast(predict, src=0); tp.broadcast(accept_index, src=0); tp.broadcast(num_correct, src=0)
        return predict, num_correct + 1, accept_index
    ewc.eagle_sample = dice_eagle_sample

    # --- DICE child scores of a tree: renorm_draft_probs inside a drafting context
    orig_renorm = ew2.renorm_draft_probs

    def renorm_draft_probs(next_token_logits, sampling_info, use_rejection_sampling):
        ctx = ST.ctx
        if ctx is None or use_rejection_sampling or not next_token_logits.size(0):
            return orig_renorm(next_token_logits, sampling_info, use_rejection_sampling)
        rows = next_token_logits.shape[0]
        return dice_child_probs(next_token_logits, ctx["seeds"][:rows], ctx["pos"][:rows], ST.a_t, ST.bT_t, ST.hot)
    ew2.renorm_draft_probs = renorm_draft_probs

    def _setup(worker):
        """Static buffers, allocated once before the draft CUDA graphs are captured."""
        _ensure()
        if ST.ready or worker.topk <= 1:
            return
        hot = getattr(worker, "hot_token_id", None)
        ST.hot = hot.to(torch.int64).contiguous() if hot is not None else None
        ST.ready = True

    orig_cap = ew2.EagleDraftWorker._capture_cuda_graphs

    def _capture_cuda_graphs(self):
        _setup(self)
        return orig_cap(self)
    ew2.EagleDraftWorker._capture_cuda_graphs = _capture_cuda_graphs

    orig_fwd = ew2.EagleDraftWorker.draft_forward

    def draft_forward(self, forward_batch):
        if self.topk <= 1 or forward_batch.forward_mode.is_idle():
            return orig_fwd(self, forward_batch)
        _setup(self)
        # the step-i children sit at forward_batch.positions + 2 (positions advance in place after each step's scores)
        ST.ctx = {"seeds": ST.seed[forward_batch.req_pool_indices].repeat_interleave(self.topk),
                  "pos": _PosView(forward_batch.positions, 2)}
        try:
            return orig_fwd(self, forward_batch)
        finally:
            ST.ctx = None
    ew2.EagleDraftWorker.draft_forward = draft_forward

    # root expansion (the children of the new bonus token): prefill -> seq_lens + 1; decode (seq_lens not yet advanced)
    # -> seq_lens + accept_lens + 1
    orig_pre = ew2.EagleDraftWorker._draft_extend_for_prefill

    def _draft_extend_for_prefill(self, batch, *a, **k):
        if self.topk <= 1 or batch.forward_mode.is_idle():
            return orig_pre(self, batch, *a, **k)
        _setup(self)
        ST.ctx = {"seeds": ST.seed[batch.req_pool_indices], "pos": batch.seq_lens + 1}
        try:
            return orig_pre(self, batch, *a, **k)
        finally:
            ST.ctx = None
    ew2.EagleDraftWorker._draft_extend_for_prefill = _draft_extend_for_prefill

    orig_dec = ew2.EagleDraftWorker._draft_extend_for_decode

    def _draft_extend_for_decode(self, batch, batch_result, **kw):
        if self.topk <= 1 or batch.forward_mode.is_idle():
            return orig_dec(self, batch, batch_result, **kw)
        _setup(self)
        ST.ctx = {"seeds": ST.seed[batch.req_pool_indices], "pos": batch.seq_lens + batch_result.accept_lens + 1}
        try:
            return orig_dec(self, batch, batch_result, **kw)
        finally:
            ST.ctx = None
    ew2.EagleDraftWorker._draft_extend_for_decode = _draft_extend_for_decode


class _PosView:
    """forward_batch.positions + offset, evaluated when sliced (the steps add 1 to positions in place)."""
    def __init__(self, pos, off):
        self.p, self.off = pos, off

    def __getitem__(self, sl):
        return self.p[sl] + self.off


HOOKS = {"sglang.srt.model_executor.model_runner": _patch_sampler, "sglang.srt.speculative.eagle_worker_v2": _patch_spec}


class _PostImport(importlib.abc.MetaPathFinder):
    """Runs HOOKS[name] right after module `name` has been executed (patches land before any instance exists)."""

    def find_spec(self, name, path, target=None):
        cb = HOOKS.get(name)
        if cb is None:
            return None
        for f in sys.meta_path:
            if f is self or not hasattr(f, "find_spec"):
                continue
            spec = f.find_spec(name, path, target)
            if spec is not None:
                break
        else:
            return None
        orig = spec.loader.exec_module

        def exec_module(module):
            orig(module)
            cb()
        spec.loader.exec_module = exec_module
        return spec


def install():
    """Called by site/sitecustomize.py in every process of a server started with DICE_MTP=1."""
    for name, cb in HOOKS.items():
        if name in sys.modules:
            cb()
    sys.meta_path.insert(0, _PostImport())
