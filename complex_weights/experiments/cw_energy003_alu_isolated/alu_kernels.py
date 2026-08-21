# cw_energy003 kernels — COMPUTE-BOUND, ALU-isolated op-energy on 5060ti.
# Every prior energy bench (cw_energy001/002, microbench) was MEMORY-bound: one
# op per 2 HBM loads -> measured bandwidth, not the add-vs-mul ALU trade. Here
# operands live in registers and are reused REUSE times with NO loads in the hot
# loop -> arithmetic intensity -> infinity -> compute-bound. This finally isolates
# the ALU op energy the whole "replace mul with add" thesis rests on.
#
# OP under test (one instr-ish each), plus a common `a += eps` per iter (equal
# overhead on every path, so path deltas = the op under test):
#   0 MAC  : acc += a*b        -> single fused FMA (the mul we'd delete)
#   1 ADD  : acc += a+b        -> phase angle-add proxy (add, no reconstruction)
#   2 L1   : acc += |a-b|      -> AdderNet metric (sub+abs+add)
#   3 SHIFT: acc += a*bpow2    -> ShiftAdd proxy (mul by power-of-two ~ shift)
import triton
import triton.language as tl


@triton.jit
def _alu(out_ptr, M, OP: tl.constexpr, REUSE: tl.constexpr, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < M
    a = offs.to(tl.float32) * 1e-7 + 1.0
    b = offs.to(tl.float32) * 3e-7 + 0.5
    acc = tl.zeros((BLOCK,), dtype=tl.float32)
    for _ in range(REUSE):
        if OP == 0:
            acc += a * b
        elif OP == 1:
            acc += a + b
        elif OP == 2:
            acc += tl.abs(a - b)
        else:
            acc += a * 4.0            # multiply by power-of-two == bit-shift
        a = a + 1e-6                  # common overhead, prevents loop-hoist/CSE
    tl.store(out_ptr + offs, acc, mask=mask)


def run_alu(out, M, op, reuse, BLOCK=256):
    _alu[(triton.cdiv(M, BLOCK),)](out, M, OP=op, REUSE=reuse, BLOCK=BLOCK)
