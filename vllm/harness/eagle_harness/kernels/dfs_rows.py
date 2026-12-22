# Copyright 2026 Eagle AI Corp.
# SPDX-License-Identifier: LicenseRef-Eagle-4-Source-Available

"""Verify rows in depth-first order, best child first, in one launch per round.

:meth:`~eagle_harness.core.draft_tree.DraftTree.verify_rows` returns the rows in node order (layer by layer). Any
topological order verifies the same tree, but vLLM resumes a request from the chain-order row ``accepted - 1``: the
linear-attention state and the KV of an accepted path that is not a row prefix have to be moved there after every
round (:class:`~eagle_harness.vllm.gdn_tree_verify.LinearStateCommit`, ~38 MB of GDN state per request on Qwen3.8-27B
at TP4). Siblings are numbered best first, so the pre-order that visits lower rows first puts the path of best children
at rows ``0 .. d``: a round that accepts along it needs no move. Same tree, same verify draws, other row numbers.

Pre-order position of row ``v`` = the number of rows ``u`` before it. With ``A(x)`` the bitmask of ``x`` and its
ancestors, ``u`` precedes ``v`` iff the lowest row of ``A(u) \\ A(v)`` is lower than the lowest row of ``A(v) \\ A(u)``
(an empty set counts lowest: an ancestor precedes its descendants). Rows are numbered parents first, so the lowest row
of such a set is the child of the last common ancestor on that side, and sibling rows order as the siblings do.
"""

from __future__ import annotations

import torch
import triton
import triton.language as tl


@triton.jit
def _dfs_rows_kernel(tokens_ptr, parents_ptr, out_tokens_ptr, out_parents_ptr, stride_t, stride_p, stride_ot,
                     stride_op, R, BLOCK: tl.constexpr):
    b = tl.program_id(0).to(tl.int64)
    r = tl.arange(0, BLOCK)
    valid = r < R
    par = tl.load(parents_ptr + b * stride_p + r, mask=valid, other=-1).to(tl.int64)
    one = tl.full((BLOCK,), 1, tl.int64)
    anc = tl.where(valid, one << r.to(tl.int64), 0)
    cur = par
    for _ in range(BLOCK):  # walk up: every row reaches the root within R - 1 steps
        has = cur >= 0
        safe = tl.where(has, cur, 0)
        anc = anc | tl.where(has, one << safe, 0)
        cur = tl.where(has, tl.load(parents_ptr + b * stride_p + safe, mask=has, other=-1).to(tl.int64), -1)
    au = anc[:, None]
    av = anc[None, :]
    common = au & av
    du = au & ~common
    dv = av & ~common
    lbu = du & (-du)
    lbv = dv & (-dv)
    before = (lbu < lbv) & valid[:, None]
    pos = tl.sum(before.to(tl.int32), axis=0)  # [BLOCK] over v
    # new tokens: row v (>= 1) goes to pos(v); token of row v is tokens[v - 1]
    tok = tl.load(tokens_ptr + b * stride_t + (r - 1), mask=valid & (r >= 1), other=0)
    tl.store(out_tokens_ptr + b * stride_ot + (pos - 1), tok, mask=valid & (r >= 1))
    ppos = tl.gather(pos, tl.where(par >= 0, par, 0).to(tl.int32), axis=0)
    newpar = tl.where(par >= 0, ppos, -1)
    tl.store(out_parents_ptr + b * stride_op + pos, newpar.to(tl.int32), mask=valid)


def dfs_rows(tokens: torch.Tensor, parent_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    """``(tokens [bs, C], parent_rows [bs, C + 1] int32)`` of rows in parents-first order -> the same tree in pre-order,
    lower rows (better siblings) first. Up to 63 rows per request."""
    bs, rows = parent_rows.shape
    assert tokens.shape == (bs, rows - 1) and rows <= 63
    out_t = torch.empty_like(tokens)
    out_p = torch.empty_like(parent_rows)
    if bs:
        _dfs_rows_kernel[(bs,)](tokens, parent_rows, out_t, out_p, tokens.stride(0), parent_rows.stride(0),
                                out_t.stride(0), out_p.stride(0), rows, BLOCK=max(16, triton.next_power_of_2(rows)))
    return out_t, out_p


def dfs_rows_reference(tokens: torch.Tensor, parent_rows: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
    out_t, out_p = torch.empty_like(tokens), torch.empty_like(parent_rows)
    for b in range(parent_rows.shape[0]):
        par = parent_rows[b].tolist()
        kids = {i: [] for i in range(len(par))}
        for v in range(1, len(par)):
            kids[par[v]].append(v)
        order, stack = [], [0]
        while stack:
            v = stack.pop()
            order.append(v)
            stack.extend(sorted(kids[v], reverse=True))
        pos = {v: i for i, v in enumerate(order)}
        for v in range(1, len(par)):
            out_t[b, pos[v] - 1] = tokens[b, v - 1]
            out_p[b, pos[v]] = pos[par[v]]
        out_p[b, 0] = -1
    return out_t, out_p
