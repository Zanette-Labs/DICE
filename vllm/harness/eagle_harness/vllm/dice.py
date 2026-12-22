# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available
"""DICE (Draw-Informed Candidate Selection) for the EAGLE-4 tree on vLLM: on when ``$EH_DICE`` is set (unset: the released
tree, unchanged).

vLLM's verify (:mod:`~eagle_harness.vllm.tree_accept`) takes each tree row's token as vLLM's sampler would draw it,
``argmax_v(l(v) / T + g(seed, row_pos, v))`` with vLLM's Gumbel noise keyed by the request's seed, the row's own position
and the token id, and vLLM's sampler without speculation draws the same noise. The output is then a function of the target
and the seed alone, whatever tree was drafted. This module changes the draft only: a node's children rank by
``d + noise T g(seed, key, v)`` over the draft's candidates, with ``key`` the position of the parent row (the index
vLLM's verify keys that row's draw by), and their scores are ``softmax((d + noise T g) / scale)``, which the tree's
cumulative scores, the verify-row choice and the depth stop read in place of the draft's own probabilities.

Keys: the root of a round sits at the committed length ``c`` (vLLM's ``seq_lens - num_rejected``); a step-``s`` row of the
tree drafter runs at draft position ``c + s - 1`` and is the depth-``s`` node at target position ``c + s``, so its children
take key ``c + s``. ``T`` is the request's own temperature (0: a plain top-k tree).

``$EH_DICE``: ``noise=<float>,scale=<float>``. With the paper's parameters, ``softmax((alpha d + T g) / sigma)``,
``noise = 1 / alpha`` and ``scale = sigma / alpha``.
"""

from __future__ import annotations

import logging
import os
from dataclasses import dataclass
from typing import Optional, Tuple

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)


@dataclass(frozen=True)
class DiceSpec:
    noise: float
    scale: float


def dice_spec() -> Optional[DiceSpec]:
    """``$EH_DICE`` parsed, or None when unset (a bad value raises: a typo must not fall back to the released tree)."""
    text = os.environ.get("EH_DICE", "")
    if not text:
        return None
    values = dict(item.split("=", 1) for item in text.split(","))
    unknown = set(values) - {"noise", "scale"}
    if unknown or set(values) != {"noise", "scale"}:
        raise ValueError(f"$EH_DICE must be noise=<float>,scale=<float>, got {text!r}")
    return DiceSpec(noise=float(values["noise"]), scale=float(values["scale"]))


class _Context:
    """Per process: the tables a DICE candidate call reads. Every tensor keeps its address across rounds, so the drafter's
    captured growth graphs replay with the current round's values."""

    def __init__(self, spec: DiceSpec, depth: int, max_reqs: int, device):
        self.spec = spec
        # per draft step (step 0: the draft prefill's depth-1 children)
        self.noise = torch.full((depth + 1,), spec.noise, dtype=torch.float32, device=device)
        self.scale = torch.full((depth + 1,), spec.scale, dtype=torch.float32, device=device)
        # Per request row, staged by one launch at the start of each propose. vLLM's seed and temperature tables are
        # UvaBackedTensors whose `.gpu` is a round-robin pool buffer the host rewrites: a graph must never hold one.
        self.req = torch.arange(max_reqs, dtype=torch.int64, device=device)  # identity: the tables below are per row
        self.root = torch.zeros(max_reqs, dtype=torch.int64, device=device)  # committed length c per row
        self.seeds = torch.zeros(max_reqs, dtype=torch.int64, device=device)
        self.temperature = torch.zeros(max_reqs, dtype=torch.float32, device=device)
        self.call: Optional[Tuple[torch.Tensor, int, int, int]] = None  # (keys [rows], key offset, step, rows per request)


@triton.jit
def _stage_round(IDX, SEQ, REJ, SEEDS_IN, TEMP_IN, ROOT, SEEDS, TEMP, n):
    b = tl.program_id(0)
    if b < n:
        slot = tl.load(IDX + b).to(tl.int64)
        tl.store(ROOT + b, tl.load(SEQ + b).to(tl.int64) - tl.load(REJ + b).to(tl.int64))
        tl.store(SEEDS + b, tl.load(SEEDS_IN + slot).to(tl.int64))
        tl.store(TEMP + b, tl.load(TEMP_IN + slot).to(tl.float32))


def _dice_candidates(model, hidden: torch.Tensor, k: int, ctx: _Context) -> Tuple[torch.Tensor, torch.Tensor]:
    from eagle_harness.kernels.candidate_ops import candidate_head
    from eagle_harness.kernels.dice import dice_children

    keys, offset, step, rows_per_req = ctx.call
    scores, vocab_start = model._scores(hidden)
    logits, tokens, _ = candidate_head(
        scores,
        model.lm_head.weight,
        hidden,
        num_candidates=model.num_candidates,
        vocab_start=vocab_start,
        top_k=0,
        all_gather=model._gather_candidates if model.candidate_gather is not None else None,
    )
    rows = hidden.shape[0]
    logits = logits.reshape(rows, -1)
    tokens = tokens.reshape(rows, -1)
    if tokens.dtype != torch.int64:
        tokens = tokens.to(torch.int64)
    bs = rows // rows_per_req
    return dice_children(
        logits,
        tokens,
        k,
        seeds=ctx.seeds,
        req_index=ctx.req[:bs],
        keys=keys,
        key_offset=offset,
        temperature=ctx.temperature,
        noise_scale=ctx.noise,
        score_scale=ctx.scale,
        step=step,
        rows_per_req=rows_per_req,
    )


def install() -> None:
    """Patch the vLLM adapter's draft candidate calls (no-op when ``$EH_DICE`` is unset)."""
    spec = dice_spec()
    if spec is None:
        return
    from eagle_harness.vllm import models as models_module
    from eagle_harness.vllm.speculator import HarnessSpeculator
    from eagle_harness.vllm.tree_drafter import TreeDrafter

    if getattr(HarnessSpeculator, "_dice", False):
        return
    HarnessSpeculator._dice = True

    model_cls = models_module.LlamaForCausalLMEagle4
    candidate_topk = model_cls.candidate_topk

    def candidate_topk_dice(self, hidden, k):
        ctx = getattr(self, "_dice_ctx", None)
        if ctx is None or ctx.call is None:
            return candidate_topk(self, hidden, k)
        try:
            return _dice_candidates(self, hidden, k, ctx)
        finally:
            ctx.call = None

    model_cls.candidate_topk = candidate_topk_dice

    propose = HarnessSpeculator.propose

    def propose_dice(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                     num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds, *args, **kwargs):
        if self.tree_mode:
            ctx = getattr(self.model, "_dice_ctx", None)
            if ctx is None:
                ctx = _Context(spec, self.drafter.depth, self.draft_tokens.shape[0], self.draft_tokens.device)
                self.model._dice_ctx = ctx
                logger.info("eagle-harness: DICE tree on: %s", spec)
            n = input_batch.num_reqs
            if n:
                _stage_round[(n,)](input_batch.idx_mapping, input_batch.seq_lens, num_rejected, seeds, temperature,
                                   ctx.root, ctx.seeds, ctx.temperature, n)
        return propose(self, input_batch, attn_metadata, slot_mappings, last_hidden_states, aux_hidden_states,
                       num_sampled, num_rejected, last_sampled, next_prefill_tokens, temperature, seeds, *args, **kwargs)

    HarnessSpeculator.propose = propose_dice

    load_model = HarnessSpeculator.load_model

    def load_model_dice(self, target_model):
        out = load_model(self, target_model)
        if self.tree_mode and getattr(self.model, "_dice_ctx", None) is None:
            # before any graph capture: the draft prefill's FULL graph records the DICE depth-1 children
            ctx = _Context(spec, self.drafter.depth, self.draft_tokens.shape[0], self.draft_tokens.device)
            self.model._dice_ctx = ctx
            logger.info("eagle-harness: DICE tree on: %s", spec)
        return out

    HarnessSpeculator.load_model = load_model_dice

    prefill = HarnessSpeculator._prefill

    def prefill_dice(self, num_reqs, *args, **kwargs):
        """The draft prefill's depth-1 children: key = the root's position c, one row per request. Set here, not in
        propose, so that vLLM's captured FULL prefill graph (replayed instead of this call) holds the DICE launch."""
        ctx = getattr(self.model, "_dice_ctx", None) if self.tree_mode else None
        if ctx is not None:
            ctx.call = (ctx.root[:num_reqs], 0, 0, 1)
        try:
            return prefill(self, num_reqs, *args, **kwargs)
        finally:
            if ctx is not None:
                ctx.call = None

    HarnessSpeculator._prefill = prefill_dice

    step_fn = TreeDrafter._step

    def step_dice(self, bs, step, committed, block_table, slots, blocks, offsets, positions):
        ctx = getattr(self.model, "_dice_ctx", None)
        if ctx is not None:
            # step-s rows run at draft position c + s - 1 and hold the depth-s nodes at target position c + s: their children's key
            ctx.call = (positions, 1, step, self.top_k)
        try:
            return step_fn(self, bs, step, committed, block_table, slots, blocks, offsets, positions)
        finally:
            if ctx is not None:
                ctx.call = None

    TreeDrafter._step = step_dice
