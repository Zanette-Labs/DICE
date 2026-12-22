"""Counter-based Gumbel(0, 1) draws: g(seed, pos, v) is a pure function of (request seed, absolute output position,
target-vocabulary id), so the drafter can read the draw of any future position and the verifier uses the same value,
for any batch, sequence length or tree, without a stored table.
u = splitmix64(seed, pos, v) -> 24-bit uniform in (0, 1) -> g = -log(-log(u)) in float32 (-log(u) is computed from
1 - u for u > 1/2, so no u rounds to 1 and g stays finite, max ~17.3)."""
import torch

_M64 = (1 << 64) - 1


def _c(x):                                     # an unsigned 64-bit constant as a signed int64 (two's complement)
    return x - (1 << 64) if x >= 1 << 63 else x


K1, K2, K3 = _c(0x9E3779B97F4A7C15), _c(0xD1B54A32D192ED03), _c(0xABC98388FB8FAC03)
M1, M2 = _c(0xBF58476D1CE4E5B9), _c(0x94D049BB133111EB)


def _srl(x, k):                                # logical right shift of int64
    return (x >> k) & ((1 << (64 - k)) - 1)


def _mix(x):                                   # splitmix64 finaliser (wrapping int64 arithmetic)
    x = x ^ _srl(x, 30)
    x = x * M1
    x = x ^ _srl(x, 27)
    x = x * M2
    return x ^ _srl(x, 31)


def gumbel_rows(seed, pos, vocab, ids=None):
    """Gumbel rows [n, V'] for requests seed [n] (int64) at output positions pos [n] (int64); columns = target ids
    0..vocab-1, or the target ids `ids` [V']."""
    dev = pos.device
    v = torch.arange(vocab, device=dev, dtype=torch.int64) if ids is None else ids.to(torch.int64)
    x = _mix(seed.to(torch.int64)[:, None] * K1 + pos.to(torch.int64)[:, None] * K2) + v[None, :] * K3
    x = _mix(x)
    k = _srl(x, 40)                                                   # 24 bits; u = (k + 0.5) 2^-24 in (0, 1)
    u = (k.to(torch.float32) + 0.5) * (2.0 ** -24)
    v = ((16777215 - k).to(torch.float32) + 0.5) * (2.0 ** -24)      # 1 - u, exact (no rounding of u to 1)
    w = 1.0 - v
    e_hi = torch.where(w == 1.0, v, torch.log(w) * v / (w - 1.0))     # -log1p(-v) (Kahan)
    e = torch.where(k < 8388608, -torch.log(u), e_hi)
    return -torch.log(e)
