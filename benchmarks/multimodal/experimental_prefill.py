"""VL symmetric W4 prefill: load each packed byte once, then interleave nibbles."""

import triton
import triton.language as tl


@triton.jit
def packed_gemm(
    X,
    W,
    S,
    Y,
    Inverse,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    XS: tl.constexpr,
    SCALE_INPUT: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    byte_k = tl.arange(0, BK // 2)
    local_k = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(K, BK)):
        k = start * BK + local_k
        x = tl.load(X + m[:, None] * XS + k[None, :], (m[:, None] < M) & (k[None, :] < K), other=0)
        if SCALE_INPUT:
            inverse = tl.load(Inverse + k, k < K, other=0)
            x = (x.to(tl.float32) * inverse[None, :].to(tl.float32)).to(tl.float16)
        byte = tl.load(
            W + n[:, None] * (K // 2) + start * (BK // 2) + byte_k[None, :],
            (n[:, None] < N) & (start * (BK // 2) + byte_k[None, :] < K // 2),
            other=0,
        ).to(tl.int32)
        low = (byte & 15) - 8
        high = (byte >> 4) - 8
        code = tl.interleave(low, high)
        scale = tl.load(
            S + n[:, None] * (K // 128) + k[None, :] // 128,
            (n[:, None] < N) & (k[None, :] < K),
            other=0,
        )
        weight = (code.to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
        acc += tl.dot(x, tl.trans(weight))
    tl.store(Y + m[:, None] * N + n[None, :], acc, (m[:, None] < M) & (n[None, :] < N))
