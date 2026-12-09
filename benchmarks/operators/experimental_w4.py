"""Symmetric group128 W4 prefill experiments; no persistent dense weights."""

import triton
import triton.language as tl


@triton.jit
def prefill_gemm(
    X,
    W,
    S,
    Y,
    Bias,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    XS: tl.constexpr,
    BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    FAST_DEQUANT: tl.constexpr = True,
    BROADCAST_SCALE: tl.constexpr = True,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    # BK divides group128: one scale per column serves the entire K tile.
    tl.static_assert(BK == 64 or BK == 128)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + kk
        x = tl.load(X + m[:, None] * XS + k[None, :], (m[:, None] < M) & (k[None, :] < K), other=0)
        byte = tl.load(
            W + n[None, :] * (P // 2) + k[:, None] // 2,
            (n[None, :] < N) & (k[:, None] < K),
            other=0,
        ).to(tl.uint32)
        raw = (byte >> ((k[:, None] % 2) * 4)) & 15
        if BROADCAST_SCALE:
            scale = tl.load(S + n * (P // 128) + (start * BK) // 128, n < N, other=0)[None, :]
        else:
            scale = tl.load(
                S + n[None, :] * (P // 128) + k[:, None] // 128,
                (n[None, :] < N) & (k[:, None] < K),
                other=0,
            )
        if FAST_DEQUANT:
            # Half bits 0x6400|n encode 1024+n exactly. Subtraction gives
            # n-8 exactly, followed by one correctly rounded FP16 multiply.
            code = (raw | 0x6400).to(tl.uint16).to(tl.float16, bitcast=True) - 1032.0
            weight = (code.to(tl.float16) * scale).to(tl.float16)
        else:
            weight = ((raw.to(tl.int32) - 8).to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
        acc += tl.dot(x, weight)
    if BIAS:
        acc += tl.load(Bias + n, n < N, other=0)[None, :].to(tl.float32)
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))
