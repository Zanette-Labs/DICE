# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Fewer launches on the draft's paths (``$EH_FUSED_ROWS``, default on). The draft computes the same function; only how
many kernels it takes and where the FC's columns are computed change.

- :func:`allreduce_add_norm`: a row-parallel projection's all-reduce, the residual add and the next RMSNorm in one
  FlashInfer kernel (``kARResidualRMSNorm``), the fusion vLLM's compile pass applies to the target and to the draft
  prefill. The draft tree's row forwards run outside torch.compile and paid an all-reduce plus vLLM's
  ``fused_add_rms_norm`` twice per step.
- :func:`step_input`: a draft step's input in one launch: the frontier's draft KV slots into ``ancestors`` (was a cast
  and a strided copy), the token embeddings and input hidden states side by side, and both input RMSNorms (was
  :func:`~eagle_harness.vllm.draft_rows.stack_layer_input` plus a norm launch).
- :func:`aux_gather_norm`: the draft prefill's FC input in one launch: each verify row's target aux hidden states moved to
  path order and RMS-normed per chunk (``fc_norm``), was a gather per aux tensor, two ``cat`` and a norm per chunk.
- :func:`rope_store`: a draft step's rotary on q and k plus the draft KV write in one launch (was vLLM's rotary kernel and
  :func:`~eagle_harness.vllm.draft_rows.store_rows_kv`), bitwise the same.
- :class:`ColumnFC`: the replicated FC (``3 H -> H``, 157 MB at H = 5120) as column shards, ``H / tp`` output columns per
  rank, all-gathered over NVLink multicast. Each rank reads a quarter of the weight at TP4.

RMSNorm here is vLLM's: fp32 variance, ``(x * rsqrt(var + eps))`` rounded to the weight dtype, times the weight.
"""

from __future__ import annotations

import logging
import os
from typing import Any

import torch
import triton
import triton.language as tl

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("EH_FUSED_ROWS", "1") != "0"
_PDL_ADVANCE_LAUNCH_TOKENS = 16  # vLLM's: at most this many rows, the all-reduce triggers completion early


# ---------------------------------------------------------------------------------------------- all-reduce + add + norm
def allreduce_add_norm(partial: torch.Tensor, residual: torch.Tensor, norm: Any) -> tuple[torch.Tensor, torch.Tensor] | None:
    """``(rms_norm(all_reduce(partial) + residual), all_reduce(partial) + residual)`` in one FlashInfer launch, or None
    where vLLM would not use FlashInfer's all-reduce for ``partial`` (the caller then takes the unfused path).

    ``partial``: the rank's unreduced output of a row-parallel projection ``[rows, H]`` (overwritten with the normed
    rows); ``residual`` is read, not written; ``norm``: vLLM's ``RMSNorm``.
    """
    if not ENABLED or partial.dim() != 2 or not partial.is_contiguous() or not residual.is_contiguous():
        return None
    if getattr(norm, "weight", None) is None or not getattr(norm, "has_weight", True):
        return None
    try:
        from vllm.distributed import get_tp_group
        from vllm.distributed.device_communicators.flashinfer_all_reduce import get_fi_ar_workspace
        import flashinfer.comm as flashinfer_comm
    except ImportError:
        return None
    comm = getattr(get_tp_group(), "device_communicator", None)
    fi = getattr(comm, "fi_ar_comm", None)
    if fi is None or fi.disabled or not fi.should_use_fi_ar(partial):
        return None
    rows, hidden = partial.shape
    workspace = get_fi_ar_workspace(
        world_size=fi.world_size,
        rank=fi.rank,
        max_token_num=fi.max_num_tokens,
        hidden_dim=hidden,
        dtype=partial.dtype,
        group=fi.group,
    )
    if workspace is None:
        return None
    summed = torch.empty_like(residual)
    flashinfer_comm.allreduce_fusion(
        input=partial,
        workspace=workspace,
        pattern=flashinfer_comm.AllReduceFusionPattern.kARResidualRMSNorm,
        launch_with_pdl=True,
        output=None,
        residual_out=summed,
        norm_out=partial,
        residual_in=residual,
        rms_gamma=norm.weight,
        rms_eps=norm.variance_epsilon,
        fp32_acc=True,
        trigger_completion_at_end=rows > _PDL_ADVANCE_LAUNCH_TOKENS,
    )
    return partial, summed


def row_parallel_partial(layer: Any, x: torch.Tensor) -> torch.Tensor | None:
    """A ``RowParallelLinear``'s output before its all-reduce (None where the layer is not a plain one)."""
    if getattr(layer, "bias", None) is not None or not getattr(layer, "input_is_parallel", False):
        return None
    if getattr(layer, "tp_size", 1) <= 1 or not getattr(layer, "reduce_results", False):
        return None
    return layer.quant_method.apply(layer, x)


# ---------------------------------------------------------------------------------------------- RMSNorm rows
@triton.jit
def _norm_row(x, w, eps, H):
    x = x.to(tl.float32)
    r = 1.0 / tl.sqrt(tl.sum(x * x, axis=0) / H + eps)
    return ((x * r).to(tl.bfloat16).to(tl.float32) * w.to(tl.float32)).to(tl.bfloat16)


@triton.jit
def _step_input_kernel(
    table,
    ids,
    hidden,
    out,
    w_embed,
    w_hidden,
    anc,
    slots,
    stride_table,
    stride_hidden,
    stride_anc_b,
    stride_anc_k,
    stride_slots_b,
    stride_slots_k,
    anc_col,
    eps,
    H,
    K: tl.constexpr,
    WRITE_ANC: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, half = tl.program_id(0), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    ok = cols < H
    if half == 0:
        token = tl.load(ids + row).to(tl.int64)
        x = tl.load(table + token * stride_table + cols, mask=ok, other=0.0)
        w = tl.load(w_embed + cols, mask=ok, other=0.0)
        if WRITE_ANC:
            b, lane = row // K, row % K
            slot = tl.load(slots + b * stride_slots_b + lane * stride_slots_k)
            tl.store(anc + b * stride_anc_b + lane * stride_anc_k + anc_col, slot.to(tl.int32))
    else:
        x = tl.load(hidden + row.to(tl.int64) * stride_hidden + cols, mask=ok, other=0.0)
        w = tl.load(w_hidden + cols, mask=ok, other=0.0)
    y = _norm_row(x, w, eps, H)
    tl.store(out + row.to(tl.int64) * 2 * H + half * H + cols, y, mask=ok)


def step_input(
    table: torch.Tensor,
    ids: torch.Tensor,
    hidden: torch.Tensor,
    w_embed: torch.Tensor,
    w_hidden: torch.Tensor,
    eps: float,
    *,
    ancestors: torch.Tensor | None = None,
    slots: torch.Tensor | None = None,
    anc_col: int = 0,
    top_k: int = 1,
) -> torch.Tensor:
    """``[rows, 2 H]``: ``cat(rms_norm(table[ids]), rms_norm(hidden))`` per row (``table``: the full embedding table).
    With ``ancestors`` (``[bs, K, depth]`` int32) also ``ancestors[b, j, anc_col] = slots[b, j]`` (``slots`` ``[bs, K]``)."""
    rows, size = hidden.shape
    assert hidden.stride(1) == 1 and table.stride(1) == 1 and hidden.dtype == torch.bfloat16
    out = torch.empty(rows, 2 * size, dtype=hidden.dtype, device=hidden.device)
    write = ancestors is not None
    if write:
        assert ancestors.stride(2) == 1 and rows == slots.shape[0] * top_k
    anc = ancestors if write else out
    sl = slots if write else ids
    _step_input_kernel[(rows, 2)](
        table,
        ids,
        hidden,
        out,
        w_embed,
        w_hidden,
        anc,
        sl,
        table.stride(0),
        hidden.stride(0),
        ancestors.stride(0) if write else 0,
        ancestors.stride(1) if write else 0,
        slots.stride(0) if write else 0,
        slots.stride(1) if write else 0,
        anc_col,
        eps,
        size,
        K=top_k,
        WRITE_ANC=write,
        BLOCK=triton.next_power_of_2(size),
        num_warps=8,
    )
    return out


@triton.jit
def _aux_gather_norm_kernel(
    src,
    a0,
    a1,
    a2,
    a3,
    stride0,
    stride1,
    stride2,
    stride3,
    weights,
    out,
    eps,
    H,
    N: tl.constexpr,
    BLOCK: tl.constexpr,
):
    row, chunk = tl.program_id(0), tl.program_id(1)
    cols = tl.arange(0, BLOCK)
    ok = cols < H
    s = tl.load(src + row).to(tl.int64)
    if chunk == 0:
        x = tl.load(a0 + s * stride0 + cols, mask=ok, other=0.0)
    elif chunk == 1:
        x = tl.load(a1 + s * stride1 + cols, mask=ok, other=0.0)
    elif chunk == 2:
        x = tl.load(a2 + s * stride2 + cols, mask=ok, other=0.0)
    else:
        x = tl.load(a3 + s * stride3 + cols, mask=ok, other=0.0)
    w = tl.load(weights + chunk * H + cols, mask=ok, other=0.0)
    y = _norm_row(x, w, eps, H)
    tl.store(out + row.to(tl.int64) * N * H + chunk * H + cols, y, mask=ok)


def aux_gather_norm(aux: list[torch.Tensor], src: torch.Tensor, weights: torch.Tensor, eps: float) -> torch.Tensor:
    """``[rows, n H]``: ``cat([rms_norm_i(aux_i[src]) for i])`` (``weights`` ``[n, H]``, ``rows = len(src)``, ``n <= 4``)."""
    n = len(aux)
    assert 1 <= n <= 4 and all(a.stride(1) == 1 and a.dtype == torch.bfloat16 for a in aux)
    rows, size = src.shape[0], aux[0].shape[1]
    out = torch.empty(rows, n * size, dtype=aux[0].dtype, device=aux[0].device)
    ptrs = list(aux) + [aux[0]] * (4 - n)
    _aux_gather_norm_kernel[(rows, n)](
        src,
        *ptrs,
        *[p.stride(0) for p in ptrs],
        weights,
        out,
        eps,
        size,
        N=n,
        BLOCK=triton.next_power_of_2(size),
        num_warps=8,
    )
    return out


# ---------------------------------------------------------------------------------------------- column-parallel FC
class ColumnFC:
    """``x @ W.T`` of a replicated ``[out, in]`` weight with each TP rank computing ``out / tp`` columns, then a
    rank-major multicast all-gather (:class:`~eagle_harness.vllm.candidate_gather.CandidateGather`, NCCL past
    ``max_rows`` or without multicast). Returns ``[rows, out]`` as a strided view of the gather buffer, valid until the
    next call: the caller copies it (vLLM's draft prefill copies it into its hidden-state buffer at once)."""

    def __init__(self, weight: torch.Tensor, max_rows: int):
        from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size, get_tp_group

        from eagle_harness.vllm.candidate_gather import CandidateGather

        self.tp = get_tensor_model_parallel_world_size()
        out = weight.shape[0]
        assert out % self.tp == 0
        self.cols = out // self.tp
        rank = get_tensor_model_parallel_rank()
        self.weight = weight.detach()[rank * self.cols : (rank + 1) * self.cols]  # a contiguous slice of rows
        self.gather = CandidateGather(get_tp_group(), max_rows)

    def __call__(self, x: torch.Tensor) -> torch.Tensor:
        local = torch.nn.functional.linear(x, self.weight)  # [rows, out / tp]
        gathered = self.gather(local)  # [tp * rows, out / tp], rank-major
        rows = x.shape[0]
        return gathered.view(self.tp, rows, self.cols).permute(1, 0, 2).reshape(rows, self.tp * self.cols)


# ---------------------------------------------------------------------------------------------- rotary + draft KV store
@triton.jit
def _rotate(x, y, c, s, ROUND: tl.constexpr):
    if ROUND:  # bf16 products, then the bf16 sum (c10::BFloat16 arithmetic)
        ox = ((x * c).to(tl.bfloat16).to(tl.float32) - (y * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
        oy = ((y * c).to(tl.bfloat16).to(tl.float32) + (x * s).to(tl.bfloat16).to(tl.float32)).to(tl.bfloat16)
    else:  # fp32 math, one rounding
        ox = (x * c - y * s).to(tl.bfloat16)
        oy = (y * c + x * s).to(tl.bfloat16)
    return ox, oy


@triton.jit
def _rope_store_kernel(
    q,
    k,
    v,
    positions,
    cos_sin,
    cache,
    blocks,
    offsets,
    stride_q,
    stride_k,
    stride_v,
    stride_cs,
    stride_cb,
    stride_cslot,
    stride_ch,
    HQ,
    HK,
    D: tl.constexpr,
    HALF: tl.constexpr,
    HB: tl.constexpr,
    ROUND: tl.constexpr,
):
    # one program per (row, q or kv): all heads of the row as an [HB, HALF] tile
    row, part = tl.program_id(0), tl.program_id(1)
    pos = tl.load(positions + row).to(tl.int64)
    i = tl.arange(0, HALF)
    h = tl.arange(0, HB)
    c = tl.load(cos_sin + pos * stride_cs + i).to(tl.bfloat16).to(tl.float32)[None, :]
    s = tl.load(cos_sin + pos * stride_cs + HALF + i).to(tl.bfloat16).to(tl.float32)[None, :]
    r = row.to(tl.int64)
    if part == 0:
        ok = (h < HQ)[:, None]
        base = q + r * stride_q + h[:, None] * D + i[None, :]
        ox, oy = _rotate(tl.load(base, mask=ok, other=0.0).to(tl.float32),
                         tl.load(base + HALF, mask=ok, other=0.0).to(tl.float32), c, s, ROUND)
        tl.store(base, ox, mask=ok)
        tl.store(base + HALF, oy, mask=ok)
    else:
        ok = (h < HK)[:, None]
        base = k + r * stride_k + h[:, None] * D + i[None, :]
        ox, oy = _rotate(tl.load(base, mask=ok, other=0.0).to(tl.float32),
                         tl.load(base + HALF, mask=ok, other=0.0).to(tl.float32), c, s, ROUND)
        dst = cache + tl.load(blocks + row) * stride_cb + tl.load(offsets + row) * stride_cslot + h[:, None] * stride_ch
        tl.store(dst + i[None, :], ox, mask=ok)
        tl.store(dst + HALF + i[None, :], oy, mask=ok)
        vb = v + r * stride_v + h[:, None] * D + i[None, :]
        tl.store(dst + D + i[None, :], tl.load(vb, mask=ok), mask=ok)
        tl.store(dst + D + HALF + i[None, :], tl.load(vb + HALF, mask=ok), mask=ok)


# vLLM's rotary kernel rotates in fp32 and rounds once (tests/test_rope_store_gpu.py: bitwise equal; bf16 products are not)
ROPE_ROUND = os.environ.get("EH_ROPE_ROUND", "0") != "0"


def can_rope_store(rope: Any, q: torch.Tensor, head_dim: int) -> bool:
    """Whether :func:`rope_store` computes ``rope``: vLLM's plain neox rotary over the whole head, bf16 rows."""
    cache = getattr(rope, "cos_sin_cache", None)
    return (
        ENABLED
        and type(rope).__name__ == "RotaryEmbedding"
        and getattr(rope, "is_neox_style", False)
        and not getattr(rope, "use_flashinfer", False)
        and getattr(rope, "rotary_dim", None) == head_dim == getattr(rope, "head_size", None)
        and cache is not None
        and cache.dim() == 2
        and cache.shape[1] == head_dim
        and q.dtype == torch.bfloat16
        and head_dim % 2 == 0
        and triton.next_power_of_2(head_dim) == head_dim
    )


def rope_store(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    positions: torch.Tensor,
    rope: Any,
    cache: torch.Tensor,
    blocks: torch.Tensor,
    offsets: torch.Tensor,
    head_dim: int,
) -> None:
    """vLLM's neox rotary on ``q`` (in place) and ``k``, with the rotated keys and ``v`` written to the draft KV cache
    ``cache[blocks, offsets]`` (``[blocks, slots, heads, 2 D]``, keys then values) in one launch; ``q`` / ``k`` / ``v``:
    ``[rows, heads * D]`` (unit last stride)."""
    rows = q.shape[0]
    hq, hk = q.shape[1] // head_dim, k.shape[1] // head_dim
    cos_sin = rope.cos_sin_cache
    if cos_sin.device != q.device:
        cos_sin = rope.cos_sin_cache = cos_sin.to(q.device)
    assert q.stride(1) == k.stride(1) == v.stride(1) == 1 and cache.stride(3) == 1 and cos_sin.stride(1) == 1
    _rope_store_kernel[(rows, 2)](
        q,
        k,
        v,
        positions,
        cos_sin,
        cache,
        blocks,
        offsets,
        q.stride(0),
        k.stride(0),
        v.stride(0),
        cos_sin.stride(0),
        cache.stride(0),
        cache.stride(1),
        cache.stride(2),
        hq,
        hk,
        D=head_dim,
        HALF=head_dim // 2,
        HB=triton.next_power_of_2(max(hq, hk)),
        ROUND=ROPE_ROUND,
        num_warps=4,
    )
