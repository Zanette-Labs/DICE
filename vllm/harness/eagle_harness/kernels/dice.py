# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available
"""Kernel of the DICE tree on vLLM: the draft reads the Gumbel draws the target will sample with.

vLLM's sampler takes the token at position ``pos`` as ``argmax_v(l(v) / T + g(seed, pos, v))``, where ``g`` is a pure
function of the request's seed, the position and the token id (``vllm.v1.worker.gpu.sample.gumbel``). The draft ranks the
children of a node by ``d(v) + noise_scale * T * g(seed, pos, v)`` over its candidates and scores them by the softmax of
these keys divided by ``score_scale``, an estimate of the probability that the target samples each child given the draws.
"""

from __future__ import annotations

from typing import Tuple

import torch
import triton
import triton.language as tl
from vllm.v1.worker.gpu.sample.gumbel import _log1p_neg_stable, murmur3_uniform32


@triton.jit
def _dice_children(
    LOGITS,
    TOKENS,
    SEEDS,
    REQ,
    NOISE_SCALE,
    SCORE_SCALE,
    OUT_TOKENS,
    SCORES,
    stride_l,
    stride_t,
    rows_per_req,
    step,
    KEYS,
    TEMP,
    NC: tl.constexpr,
    K: tl.constexpr,
    BLOCK: tl.constexpr,
    KEY_OFFSET: tl.constexpr,
):
    row = tl.program_id(0)
    b = row // rows_per_req
    slot = tl.load(REQ + b)
    # the draw index of a child is its parent row's own position (the position vLLM's sampler keys a row's draw by)
    pos = tl.load(KEYS + row).to(tl.int64) + KEY_OFFSET
    c = tl.arange(0, BLOCK)
    mask = c < NC
    logits = tl.load(LOGITS + row * stride_l + c, mask=mask, other=float("-inf")).to(tl.float32)
    tokens = tl.load(TOKENS + row * stride_t + c, mask=mask, other=0).to(tl.int64)
    # the request's own temperature (T = 0: a plain top-k, as vLLM's sampler adds no noise there)
    bt = tl.load(NOISE_SCALE + step) * tl.load(TEMP + slot).to(tl.float32)
    u = murmur3_uniform32(tl.load(SEEDS + slot).to(tl.int64), pos, tokens)
    noise = -tl.log(-_log1p_neg_stable(u))
    keys = tl.where(mask, logits + bt * noise, float("-inf"))
    peak = tl.max(keys, 0)
    e = tl.where(mask, tl.exp((keys - peak) / tl.load(SCORE_SCALE + step)), 0.0)
    probs = e / tl.sum(e, 0)
    for j in tl.static_range(K):
        best = tl.max(keys, 0)
        at = tl.min(tl.where(keys == best, c, BLOCK), 0)
        tl.store(OUT_TOKENS + row * K + j, tl.sum(tl.where(c == at, tokens, 0), 0))
        tl.store(SCORES + row * K + j, tl.sum(tl.where(c == at, probs, 0.0), 0))
        keys = tl.where(c == at, float("-inf"), keys)


def dice_children(
    logits: torch.Tensor,
    token_ids: torch.Tensor,
    count: int,
    *,
    seeds: torch.Tensor,
    req_index: torch.Tensor,
    keys: torch.Tensor,
    key_offset: int,
    temperature: torch.Tensor,
    noise_scale: torch.Tensor,
    score_scale: torch.Tensor,
    step: int,
    rows_per_req: int,
) -> Tuple[torch.Tensor, torch.Tensor]:
    """Top-``count`` children of each row under ``d + noise_scale * T * g``: ``(scores [rows, count] fp32, tokens
    [rows, count] i64)``, best first. The scores are the softmax of the keys over the row's candidates, divided by
    ``score_scale`` before the softmax. All inputs are device buffers, so the launch replays in a CUDA graph.

    ``logits``, ``token_ids``: ``[rows, candidates]``; ``seeds``: int64 per request slot; ``req_index``: int64 slots, one
    per request; ``keys``: int64 ``[rows]``, the draw index of each row's children before ``key_offset`` is added;
    ``temperature``: fp32 per request slot; ``noise_scale``, ``score_scale``: fp32 per draft step.
    """
    rows, nc = logits.shape
    device = logits.device
    scores = torch.empty((rows, count), dtype=torch.float32, device=device)
    tokens = torch.empty((rows, count), dtype=torch.int64, device=device)
    if rows == 0:
        return scores, tokens
    _dice_children[(rows,)](
        logits,
        token_ids,
        seeds,
        req_index,
        noise_scale,
        score_scale,
        tokens,
        scores,
        logits.stride(0),
        token_ids.stride(0),
        rows_per_req,
        step,
        keys,
        temperature,
        NC=nc,
        K=count,
        BLOCK=triton.next_power_of_2(nc),
        KEY_OFFSET=key_offset,
        num_warps=4 if nc <= 256 else 8,
    )
    return scores, tokens
