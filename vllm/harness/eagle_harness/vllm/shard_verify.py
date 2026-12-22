# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available
"""Gumbel-max verification on the vocabulary shards (``$EH_SHARD_VERIFY``, default on).

The harness verifies a tree with one Gumbel-max draw per verify row: the target's token at a row is
``argmax_v(processed_v + g(seed, pos, v))`` (``tree_accept.py``). vLLM computes it on the
full-vocabulary logits, which the LM head's vocabulary-parallel output reaches through an all-gather of ``[rows, vocab]``,
and draws noise for every vocabulary entry on every rank. An argmax decomposes over the shards: each rank takes the argmax
of its own shard (its noise only), the ranks exchange ``(value, token)`` pairs, and the larger value wins (ties to the
smaller token, as the full kernel's first-index argmax keeps). The draw is the same token, from the same logits and noise.

Used only where it is the same computation: rows that need no logits processing (raw logits are the T = 1 distribution;
temperature, top-k/top-p, penalties, bias need the full row), no logprobs, no sampling mask, no structured output, no
batch-sharded sampling, and a target with ``compute_logits_local``.
"""

from __future__ import annotations

import logging
import os

import numpy as np
import torch
import triton
import triton.language as tl
from vllm.v1.worker.gpu.sample.gumbel import gumbel_noised_argmax

logger = logging.getLogger(__name__)

ENABLED = os.environ.get("EH_SHARD_VERIFY", "1") != "0"
CHUNK = 2048  # shard entries per program (a row spreads over the GPU instead of one SM)


_MAXTOK: int = 2147483647


@triton.jit
def _shard_gumbel_kernel(
    logits_ptr,  # [rows, shard] (the LM head's local output)
    stride_l,
    keys_ptr,  # [rows, 2] int64, INT64_MIN on entry: word 0 = max over chunks of (orderable value << 32 | MAXTOK - token)
    expanded_idx_mapping_ptr,
    temp_ptr,
    seeds_ptr,
    pos_ptr,
    shard,
    vocab_offset,  # this rank's first global index in the gathered layout
    vocab_size,  # the real vocabulary (the gathered row is cut there)
    CHUNK: tl.constexpr,
    USE_FP64: tl.constexpr,
):
    """One program per (row, chunk of the shard): the chunk's Gumbel-max, merged into the row's key with an atomic max. The key
    orders by value, then by the smaller token (the full kernel's first-index argmax), so the merge is order-free."""
    row = tl.program_id(0).to(tl.int64)
    ch = tl.program_id(1)
    req = tl.load(expanded_idx_mapping_ptr + row)
    temp = tl.load(temp_ptr + req).to(tl.float32)
    seed = tl.load(seeds_ptr + req)
    pos = tl.load(pos_ptr + row)
    local = ch * CHUNK + tl.arange(0, CHUNK)
    token = vocab_offset + local
    mask = (local < shard) & (token < vocab_size)
    logits = tl.load(logits_ptr + row * stride_l + local, mask=mask, other=float("-inf")).to(tl.float32)
    value, idx = gumbel_noised_argmax(logits, token, mask, seed, pos, temp, IS_DRAFTING=False, USE_FP64=USE_FP64,
                                      APPLY_TEMPERATURE=False)
    bits = value.to(tl.float32).to(tl.int32, bitcast=True)
    ordered = bits ^ ((bits >> 31) & 0x7FFFFFFF)  # signed order = float order
    tok = (vocab_offset + ch * CHUNK + idx).to(tl.int64)
    key = (ordered.to(tl.int64) << 32) | (2147483647 - tok)
    tl.atomic_max(keys_ptr + row * 2, key)


@triton.jit
def _pick_kernel(all_ptr, out_ptr, local_ptr, rows, WORLD: tl.constexpr, WORLD_P: tl.constexpr):
    """``all`` [WORLD * rows, 2] int64 rank-major keys -> the token of the largest key per row; then zero this rank's own
    ``local`` keys back to INT64_MIN for the next call (the buffer persists, so no separate fill launch)."""
    row = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, WORLD_P)
    ok = r < WORLD
    k = tl.load(all_ptr + (r * rows + row) * 2, mask=ok, other=-9223372036854775807)
    best = tl.max(k, axis=0)
    tl.store(out_ptr + row, 2147483647 - (best & 0xFFFFFFFF))
    tl.store(local_ptr + row * 2, -9223372036854775807 - 1)


_KEYS: dict = {}


def _keys(rows: int, device) -> torch.Tensor:
    """A [capacity, 2] int64 buffer, word 0 of each row INT64_MIN (below every key), which every call leaves so (the pick
    resets the rows it used); word 1 stays 0 (padding to 16-byte rows)."""
    buf = _KEYS.get(device)
    if buf is None or buf.shape[0] < rows:
        buf = torch.zeros(max(rows, 256), 2, dtype=torch.int64, device=device)
        buf[:, 0] = torch.iinfo(torch.int64).min
        _KEYS[device] = buf
    return buf[:rows]


def shard_gumbel_target(local_logits, rank, world, vocab_size, expanded_idx_mapping, temperature, seeds, pos, gather,
                        use_fp64=False):
    """The target token of every row: ``gumbel_sample(full_logits, ..., apply_temperature=False)`` from the shards.

    ``gather(x [rows, 4] int32) -> [world * rows, 4]`` rank-major (16-byte rows, as the multicast all-gather needs). Three
    launches: the chunks (atomic merge), the exchange, the pick (vLLM samples outside CUDA graphs: launches cost host time)."""
    rows, shard = local_logits.shape
    dev = local_logits.device
    if rows == 0:
        return torch.empty(0, dtype=torch.int64, device=dev)
    keys = _keys(rows, dev)
    _shard_gumbel_kernel[(rows, triton.cdiv(shard, CHUNK))](
        local_logits, local_logits.stride(0), keys, expanded_idx_mapping.contiguous(), temperature, seeds,
        pos.contiguous(), shard, rank * shard, vocab_size, CHUNK=CHUNK, USE_FP64=use_fp64,
    )
    allk = gather(keys.view(torch.int32)).view(torch.int64) if world > 1 else keys
    out = torch.empty(rows, dtype=torch.int64, device=dev)
    _pick_kernel[(rows,)](allk, out, keys, rows, WORLD=world, WORLD_P=max(2, triton.next_power_of_2(world)))
    return out


def eligible(runner, input_batch, grammar_output) -> bool:
    if not ENABLED or grammar_output is not None or getattr(runner, "batch_sharder", None) is not None:
        return False
    rs = getattr(runner, "rejection_sampler", None)
    if rs is None or not getattr(rs, "_eh_shard_ok", False) or input_batch.num_draft_tokens == 0 or input_batch.num_reqs == 0:
        return False
    if not hasattr(runner.model, "compute_logits_local"):
        return False
    sampler = rs.sampler
    from vllm.v1.worker.gpu.sample.states import NO_LOGPROBS

    idx = input_batch.idx_mapping_np
    if sampler.compute_nans or sampler.return_sampling_mask:
        return False
    if sampler.sampling_states.max_num_logprobs(idx) != NO_LOGPROBS:
        return False
    if np.any(sampler.needs_logits_processing[idx]):
        return False
    return True


def install() -> None:
    """Patch GPUModelRunner.sample: an eligible verify batch computes the local logits only and leaves the target draw to
    the rejection sampler's shard path (``rejection_sampler._eh_shard``)."""
    if not ENABLED:
        return
    from vllm.distributed import get_tensor_model_parallel_rank, get_tensor_model_parallel_world_size
    from vllm.distributed.parallel_state import get_tp_group
    from vllm.v1.worker.gpu.model_runner import GPUModelRunner

    if getattr(GPUModelRunner, "_eh_shard_verify", False):
        return
    GPUModelRunner._eh_shard_verify = True
    sample = GPUModelRunner.sample

    def sample_shard(self, hidden_states, input_batch, grammar_output):
        if not eligible(self, input_batch, grammar_output):
            return sample(self, hidden_states, input_batch, grammar_output)
        model = self.model
        rs = self.rejection_sampler
        stash = {}
        compute_logits = model.compute_logits

        def local_only(h):
            local = model.compute_logits_local(h)
            stash["local"] = local
            return local[:, :1]  # the row count the sampler sizes its chunks from; never read as logits

        world = get_tensor_model_parallel_world_size()
        gather_mod = getattr(getattr(self, "speculator", None), "model", None)
        cg = getattr(gather_mod, "candidate_gather", None)

        def gather(x):
            if cg is not None:
                return cg(x)
            return get_tp_group().all_gather(x, dim=0)

        had = "compute_logits" in model.__dict__
        model.compute_logits = local_only
        rs._eh_shard = (stash, get_tensor_model_parallel_rank(), world, self.vocab_size, gather)
        try:
            return sample(self, hidden_states, input_batch, grammar_output)
        finally:
            if had:
                model.compute_logits = compute_logits
            else:
                del model.compute_logits
            rs._eh_shard = None

    GPUModelRunner.sample = sample_shard
    logger.info("eagle-harness: Gumbel-max verification on the vocabulary shards")


def shard_rows(logits, shard):
    """The local-logits rows behind the sampler's ``logits`` chunk (a row slice of ``local[:, :1]``)."""
    stash = shard[0]
    local = stash["local"]
    off = (logits.data_ptr() - local.data_ptr()) // (local.stride(0) * local.element_size())
    return local[off: off + logits.shape[0]]
