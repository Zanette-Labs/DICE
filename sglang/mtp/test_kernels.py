"""GPU check of kernels.py against torch references built on gumbel_hash.gumbel_rows.
Run from this directory on a machine with a GPU:  python test_kernels.py"""
import torch

from gumbel_hash import gumbel_rows
from kernels import dice_child_probs, gumbel_argmax

DEV = "cuda"


def test_argmax():
    """The target's token: the kernel against argmax(logits / T + g) in torch, on bf16 logits."""
    torch.manual_seed(0)
    N, V, T = 64, 128256, 0.8
    seed = torch.randint(0, 2 ** 40, (N,), device=DEV); pos = torch.randint(0, 5000, (N,), device=DEV)
    logits = (torch.randn(N, V, device=DEV) * 3).to(torch.bfloat16)
    inv_t = torch.tensor(1.0 / T, device=DEV)
    ref = torch.argmax(logits.float() / T + gumbel_rows(seed, pos, V), -1)
    got = gumbel_argmax(logits, inv_t, seed, pos)
    same = int((ref == got).sum())
    print(f"gumbel_argmax == torch: {same}/{N}")
    assert same >= N - 1, "gumbel_argmax: mismatch with the torch reference"


def test_tree_rows():
    """The nodes of a tree in one call (seed table, T, position offset) against one call with per-row seeds."""
    torch.manual_seed(1)
    N, V = 16, 128256
    logits = torch.randn(N, V, device=DEV, dtype=torch.bfloat16) * 3
    tab = torch.randint(0, 2 ** 40, (100,), device=DEV)
    rpi = torch.tensor([42], device=DEV)
    T = torch.tensor([[1.0]], device=DEV)
    pos = torch.randint(0, 5000, (N,), device=DEV)
    ref = gumbel_argmax(logits, torch.tensor(1.0, device=DEV), tab[rpi].repeat_interleave(N), pos + 1)
    new = gumbel_argmax(logits, T, tab, pos, group=N, pos_off=1, rpi=rpi, temps=True)
    same = int((ref == new).sum())
    print(f"tree rows == per-row: {same}/{N}")
    assert same == N, "tree call: mismatch with the per-row call"


def test_tail():
    """The draws are finite and follow the Gumbel law (1e8 draws); the kernel's draws equal gumbel_rows."""
    k = torch.tensor([0, 1, 8388607, 8388608, 16777214, 16777215], device=DEV)
    u = (k.double() + 0.5) / 2 ** 24
    print("exact g at the extreme counters:", (-torch.log(-torch.log(u))).tolist())
    g = gumbel_rows(torch.tensor([123], device=DEV), torch.tensor([7], device=DEV), 128256)[0]
    print("row: finite", bool(torch.isfinite(g).all()), "max", float(g.max()), "mean", float(g.mean()), "(0.5772)",
          "var", float(g.var()), "(1.6449)")
    assert bool(torch.isfinite(g).all())
    assert abs(float(g.mean()) - 0.5772) < 0.02 and abs(float(g.var()) - 1.6449) < 0.05
    G = gumbel_rows(torch.arange(800, device=DEV), torch.arange(800, device=DEV), 128256)
    tail, exact = float((G > 10).double().mean()), 1 - float(torch.exp(-torch.exp(torch.tensor(-10.0, dtype=torch.float64))))
    print("1e8 draws: finite", bool(torch.isfinite(G).all()), "max", float(G.max()), "P(g > 10)", tail, "exact", exact)
    assert bool(torch.isfinite(G).all()) and abs(tail - exact) < 0.1 * exact
    del G
    # kernel against torch on zero logits: the argmax of the draws themselves
    seed = torch.arange(64, device=DEV); pos = torch.arange(64, device=DEV)
    ref = gumbel_rows(seed, pos, 128256).argmax(1)
    out = gumbel_argmax(torch.zeros(64, 128256, device=DEV), torch.tensor(1.0, device=DEV), seed, pos)
    same = int((ref == out).sum())
    print(f"kernel argmax of the draws == torch: {same}/64")
    assert same >= 60, "kernel draws: mismatch with gumbel_hash.gumbel_rows"


def test_child_probs():
    """The draft's child scores against exp(log_softmax(a log q + bT g) / c) clamped to [lo, hi] in torch, with a
    draft vocabulary that is a subset of the target's and with a shared vocabulary."""
    torch.manual_seed(5)
    V, Vd, T, c, lo, hi = 128256, 32000, 0.8, 32.0, 4.5399929762484854e-05, 1.0 - 1e-6
    a, bt = torch.tensor(1.05, device=DEV), torch.tensor(0.9 * T, device=DEV)
    for ids in (torch.randperm(V, device=DEV)[:Vd], None):
        for N in (1, 4, 16):
            z = (torch.randn(N, Vd, device=DEV) * 4).to(torch.bfloat16)
            seed = torch.randint(0, 2 ** 40, (N,), device=DEV); pos = torch.randint(0, 5000, (N,), device=DEV)
            G = gumbel_rows(seed, pos, Vd, ids)
            ref = (torch.log_softmax(a * torch.log_softmax(z.float(), -1) + bt * G, -1) / c).exp().clamp(lo, hi)
            got = dice_child_probs(z, seed, pos, a, bt, ids)
            rel = float(((got - ref).abs() / ref).max())
            top = float((got.topk(10, -1).indices.sort(-1).values == ref.topk(10, -1).indices.sort(-1).values).float().mean())
            print(f"dice_child_probs N={N} ids={'subset' if ids is not None else 'shared'}: max rel diff {rel:.2e}, "
                  f"same top-10 {top:.4f}")
            assert rel < 1e-3 and top > 0.99, "dice_child_probs: mismatch with the torch reference"


if __name__ == "__main__":
    test_argmax()
    test_tree_rows()
    test_tail()
    test_child_probs()
    print("all kernel checks passed")
