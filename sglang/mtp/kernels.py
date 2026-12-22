"""Fused Triton kernels of DICE for SGLang's native EAGLE / MTP worker. The Gumbel draw g(seed, pos, v) is computed
in-kernel from a counter hash of (request seed, absolute output position, target token id):
  gumbel_argmax    : sampling and verification, y[n] = argmax_v(logits[n, v] / T + g(seed, pos[n], v)) over the full
                     vocabulary (the target's token of every tree node);
  dice_child_probs : drafting, the child scores softmax(a * log q[n] + bT * g(seed[n], pos[n], ids[v])) over the draft
                     vocabulary (ids = the target ids of the draft vocabulary).
All take seed / pos / a / bT as device tensors and run inside CUDA graphs without host synchronisation.
gumbel_hash.gumbel_rows is the torch reference of the draws."""
import torch
import triton
import triton.language as tl


@triton.jit
def _mix(x):
    x = x ^ (x >> 30)
    x = x * 0xBF58476D1CE4E5B9
    x = x ^ (x >> 27)
    x = x * 0x94D049BB133111EB
    return x ^ (x >> 31)


@triton.jit
def _gumbel(seed, pos, v):
    """seed, pos: uint64 scalars of the row; v: uint64 [B] target ids -> float32 Gumbel(0, 1) [B]."""
    h = _mix(seed * 0x9E3779B97F4A7C15 + pos * 0xD1B54A32D192ED03)
    x = _mix(h + v * 0xABC98388FB8FAC03)
    # u = (k + 0.5) 2^-24, k = top 24 bits.  -log(u): directly for k < 2^23; for k >= 2^23 from v = 1 - u (exact in
    # float32) as -log1p(-v), with log1p by Kahan's w = 1 - v form.
    k = (x >> 40).to(tl.int32)
    lo = k < 8388608
    u = (k.to(tl.float32) + 0.5) * 5.9604644775390625e-08
    v = ((16777215 - k).to(tl.float32) + 0.5) * 5.9604644775390625e-08
    w = 1.0 - v
    L = tl.log(tl.where(lo, u, w))                                           # one log for both halves
    e = tl.where(lo, -L, tl.where(w == 1.0, v, L * (v / (w - 1.0))))
    return -tl.log(e)


# ------------------------------------------------------------------ the target's token: argmax of logits / T + g
@triton.jit
def _argmax_part_kernel(L, sL, seed_p, pos_p, inv_t_p, sT, PV, PI, V, CH, rpi_p, G, POFF,
                        C: tl.constexpr, BLOCK: tl.constexpr, HAS_RPI: tl.constexpr, DIV_T: tl.constexpr):
    """Program (n, c): best perturbed logit and its index over columns [c * CH, (c + 1) * CH) of row n.  With
    r = n // G: seed = seed_p[rpi_p[r]] (HAS_RPI: seed_p is the seed table) or seed_p[r]; 1 / T at inv_t_p[r * sT]
    (DIV_T: the buffer holds T); the draw's position is pos_p[n] + POFF."""
    n = tl.program_id(0)
    c = tl.program_id(1)
    r = n // G
    if HAS_RPI:
        seed = tl.load(seed_p + tl.load(rpi_p + r).to(tl.int64)).to(tl.uint64)
    else:
        seed = tl.load(seed_p + r).to(tl.uint64)
    pos = (tl.load(pos_p + n).to(tl.int64) + POFF).to(tl.uint64)
    tv = tl.load(inv_t_p + r * sT).to(tl.float32)
    inv_t = 1.0 / tv if DIV_T else tv
    best_v = tl.full([BLOCK], -float("inf"), tl.float32)
    best_i = tl.zeros([BLOCK], tl.int64)
    lo = c * CH
    for s in range(0, CH, BLOCK):
        off = lo + s + tl.arange(0, BLOCK)
        m = (off < V) & (off < lo + CH)
        x = tl.load(L + n * sL + off, mask=m, other=-float("inf")).to(tl.float32) * inv_t
        x = tl.where(m, x + _gumbel(seed, pos, off.to(tl.uint64)), -float("inf"))
        upd = x > best_v
        best_v = tl.where(upd, x, best_v)
        best_i = tl.where(upd, off.to(tl.int64), best_i)
    mx = tl.max(best_v, 0)
    tl.store(PV + n * C + c, mx)
    tl.store(PI + n * C + c, tl.min(tl.where(best_v == mx, best_i, V), 0))


@triton.jit
def _argmax_reduce_kernel(PV, PI, out_p, V, C: tl.constexpr):
    n = tl.program_id(0)
    off = tl.arange(0, C)
    pv = tl.load(PV + n * C + off)
    pi = tl.load(PI + n * C + off)
    mx = tl.max(pv, 0)
    tl.store(out_p + n, tl.min(tl.where(pv == mx, pi, V), 0))       # first index among ties


def gumbel_argmax(logits, inv_t, seed, pos, out=None, chunks=8, block=2048, group=1, pos_off=0, rpi=None, temps=False):
    """y[n] = argmax_v(logits[n, v] / T + g(seed, pos[n] + pos_off, v)), each row split over `chunks` programs.
    logits [N, V] (any float dtype, row-contiguous); pos int64 [N]; `group` consecutive rows (the nodes of a tree)
    share a seed and a temperature: seed [N // group], or with rpi the seed table indexed by rpi; inv_t holds 1 / T
    (temps=True: T itself, as sampling_info.temperatures)."""
    N, V = logits.shape
    R = N // group
    sT = 1 if inv_t.numel() == R and R > 1 else 0
    ch = triton.cdiv(triton.cdiv(V, chunks), block) * block
    out = torch.empty(N, dtype=torch.int64, device=logits.device) if out is None else out
    pv = torch.empty(N, chunks, dtype=torch.float32, device=logits.device)
    pi = torch.empty(N, chunks, dtype=torch.int64, device=logits.device)
    _argmax_part_kernel[(N, chunks)](logits, logits.stride(0), seed, pos, inv_t, sT, pv, pi, V, ch,
                                     rpi if rpi is not None else seed, group, pos_off, C=chunks, BLOCK=block,
                                     HAS_RPI=rpi is not None, DIV_T=temps, num_warps=8)
    _argmax_reduce_kernel[(N,)](pv, pi, out, V, C=chunks)
    return out


# ------------------------------------------------------------------ the draft's child scores
@triton.jit
def _score_part_kernel(Z, sZ, seed_p, pos_p, ids_p, a_p, bt_p, X, PM, PS, V, CH, C: tl.constexpr,
                       HAS_IDS: tl.constexpr, BLOCK: tl.constexpr):
    """Program (n, c): x = a z + bT g over columns [c CH, (c + 1) CH) of row n (log_softmax(a log_softmax(z) + bT g)
    = log_softmax(a z + bT g): the row constant a lse(z) cancels), stored to X; partial max and sum exp."""
    n = tl.program_id(0)
    c = tl.program_id(1)
    seed = tl.load(seed_p + n).to(tl.uint64)
    pos = tl.load(pos_p + n).to(tl.uint64)
    a = tl.load(a_p)
    bt = tl.load(bt_p)
    mx = tl.full([BLOCK], -float("inf"), tl.float32)
    for s in range(0, CH, BLOCK):
        off = c * CH + s + tl.arange(0, BLOCK)
        m = (off < V) & (s + tl.arange(0, BLOCK) < CH)
        z = tl.load(Z + n * sZ + off, mask=m, other=0.0).to(tl.float32)
        v = tl.load(ids_p + off, mask=m, other=0).to(tl.uint64) if HAS_IDS else off.to(tl.uint64)
        x = tl.where(m, a * z + bt * _gumbel(seed, pos, v), -float("inf"))
        tl.store(X + n * V + off, x, mask=m)
        mx = tl.maximum(mx, x)
    M = tl.max(mx, 0)
    sm = tl.zeros([BLOCK], tl.float32)
    for s in range(0, CH, BLOCK):
        off = c * CH + s + tl.arange(0, BLOCK)
        m = (off < V) & (s + tl.arange(0, BLOCK) < CH)
        x = tl.load(X + n * V + off, mask=m, other=-float("inf"))
        sm += tl.where(m, tl.exp(x - M), 0.0)
    tl.store(PM + n * C + c, M)
    tl.store(PS + n * C + c, tl.sum(sm, 0))


@triton.jit
def _score_norm_kernel(X, PM, PS, O, sO, V, CH, INV_C, LO, HI, C: tl.constexpr, BLOCK: tl.constexpr):
    """Program (n, c): lse of row n from the partials, then O = clamp(exp((x - lse) * INV_C), LO, HI) on the chunk."""
    n = tl.program_id(0)
    c = tl.program_id(1)
    co = tl.arange(0, C)
    pm = tl.load(PM + n * C + co)
    ps = tl.load(PS + n * C + co)
    M = tl.max(pm, 0)
    lse = M + tl.log(tl.sum(ps * tl.exp(pm - M), 0))
    for s in range(0, CH, BLOCK):
        off = c * CH + s + tl.arange(0, BLOCK)
        m = (off < V) & (s + tl.arange(0, BLOCK) < CH)
        x = tl.load(X + n * V + off, mask=m, other=0.0)
        tl.store(O + n * sO + off, tl.minimum(tl.maximum(tl.exp((x - lse) * INV_C), LO), HI), mask=m)


def dice_child_probs(z, seed, pos, a, bt, ids=None, out=None, c=32.0, lo=4.5399929762484854e-05, hi=1.0 - 1e-6,
                     chunks=None, block=1024):
    """exp(s / c) clamped to [lo, hi], where s = log_softmax(a * log_softmax(z) + bT * g) is the DICE log-score of a
    row's children.  z [N, Vd] draft logits; seed / pos int64 [N] (pos = the children's output position); a, bt: 0-d
    float32 tensors (a and b * T); ids: int64 [Vd] target ids of the draft vocabulary (None: identity) -> float32
    [N, Vd].  SGLang's draft multiplies these values along a path and keeps the top nodes, so the tree ranks its
    nodes by the cumulative log-score.  Each row is split over `chunks` programs."""
    N, V = z.shape
    if chunks is None:
        chunks = max(1, min(32, triton.next_power_of_2(max(1, 264 // max(N, 1)))))
    ch = triton.cdiv(triton.cdiv(V, chunks), block) * block
    dev = z.device
    x = torch.empty(N, V, dtype=torch.float32, device=dev)
    pm = torch.empty(N, chunks, dtype=torch.float32, device=dev)
    ps = torch.empty(N, chunks, dtype=torch.float32, device=dev)
    out = torch.empty(N, V, dtype=torch.float32, device=dev) if out is None else out
    _score_part_kernel[(N, chunks)](z, z.stride(0), seed, pos, ids if ids is not None else seed, a, bt, x, pm, ps, V,
                                    ch, C=chunks, HAS_IDS=ids is not None, BLOCK=block, num_warps=4)
    _score_norm_kernel[(N, chunks)](x, pm, ps, out, out.stride(0), V, ch, 1.0 / c, lo, hi, C=chunks, BLOCK=block,
                                    num_warps=4)
    return out
