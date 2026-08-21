# cw_energy001 kernels — fused Triton MAC-reduction, two ALU paths, iso-work.
# Isolates the phase-addition compute trade the naive microbench got WRONG:
# microbench_energy.bench_lut did index_select from a GLOBAL tensor -> HBM gather
# -> memory-bound 2400pJ artifact. A real phase LUT is R entries (R=16 -> 32B),
# register/SMEM-resident, reused every tap. Here the cos table is loaded ONCE
# into registers per program and reused across the whole K-reduction, so what we
# measure is the ALU op, not bandwidth.
#
# Both kernels: out[m] = reduce over K of <one inner op>, same loads (x,w or
# theta,phi from HBM), same reduction length, high arithmetic intensity.
#   mul   : acc += x * w                       (fp16 mul + acc)   <- CUDA-core mul
#   phase : acc += cos_lut[(theta + phi) & (R-1)]  (int add + reg-LUT + acc)
# Not tensor-core: the existing verdict already says tensor-core mul ~1.2pJ wins.
# The open question is the CUDA-core ALU trade with a register-resident LUT.
import torch
import triton
import triton.language as tl

R = 16  # roots of unity; LUT = 16 fp32 = 64B, register-resident


@triton.jit
def _mac_mul(x_ptr, w_ptr, out_ptr, M, K, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(K):
        x = tl.load(x_ptr + offs * K + k, mask=mask, other=0.0).to(tl.float32)
        w = tl.load(w_ptr + offs * K + k, mask=mask, other=0.0).to(tl.float32)
        acc += x * w
    tl.store(out_ptr + offs, acc, mask=mask)


@triton.jit
def _mac_phase(th_ptr, ph_ptr, lut_ptr, out_ptr, M, K,
               RR: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    lut = tl.load(lut_ptr + tl.arange(0, RR))  # RR vals -> registers, reused
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for k in range(K):
        th = tl.load(th_ptr + offs * K + k, mask=mask, other=0)
        ph = tl.load(ph_ptr + offs * K + k, mask=mask, other=0)
        idx = (th + ph) & (RR - 1)         # int add, mod-R free
        c = tl.sum(tl.where(tl.arange(0, RR)[None, :] == idx[:, None],
                            lut[None, :], 0.0), axis=1)  # reg gather
        acc += c
    tl.store(out_ptr + offs, acc, mask=mask)


# --- live-cos paths (cw_energy002): compute cos per tap, no LUT. Tests whether
# the SFU transcendental (accurate vs fast-approx) beats the one-hot LUT / mul.
try:
    from triton.language.extra import libdevice as _ld  # fast_cosf lives here
    HAVE_FAST = True
except Exception:  # older/newer triton layout -> fast path unavailable
    HAVE_FAST = False


@triton.jit
def _fast_cos(ang):
    return _ld.fast_cosf(ang)  # __nv_fast_cosf: 1 SFU instr, low precision


@triton.jit
def _mac_cos(th_ptr, ph_ptr, out_ptr, M, K, SCALE,
             G: tl.constexpr, FAST: tl.constexpr, BLOCK: tl.constexpr):
    # amortization: sum G angle-adds, then ONE cos. Sweeping G traces the
    # break-even curve (per-tap cost = E_add + E_cos/G). K must be divisible by G.
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for grp in range(K // G):
        angsum = tl.zeros((BLOCK,), dtype=tl.int32)
        for j in range(G):
            kk = grp * G + j
            th = tl.load(th_ptr + offs * K + kk, mask=mask, other=0)
            ph = tl.load(ph_ptr + offs * K + kk, mask=mask, other=0)
            angsum += th + ph                       # cheap int-adds (substitute muls)
        ang = (angsum & 0x7FFFFFFF).to(tl.float32) * SCALE
        if FAST:
            acc += _fast_cos(ang)                    # one transcendental per G adds
        else:
            acc += tl.cos(ang)
    tl.store(out_ptr + offs, acc, mask=mask)


def run_mul(x, w, out, M, K, BLOCK=256):
    _mac_mul[(triton.cdiv(M, BLOCK),)](x, w, out, M, K, BLOCK=BLOCK)


def run_cos(th, ph, out, M, K, scale, g=1, fast=False, BLOCK=256):
    _mac_cos[(triton.cdiv(M, BLOCK),)](th, ph, out, M, K, scale,
                                       G=g, FAST=fast, BLOCK=BLOCK)


def run_phase(th, ph, lut, out, M, K, BLOCK=256):
    _mac_phase[(triton.cdiv(M, BLOCK),)](th, ph, lut, out, M, K, RR=R, BLOCK=BLOCK)
