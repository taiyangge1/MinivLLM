"""Fused VL Q/K rotation preserving each eager FP16 arithmetic boundary."""

import torch
import triton
import triton.language as tl


@triton.jit
def _rotate(
    Q,
    K,
    Cos,
    Sin,
    OQ,
    OK,
    QH: tl.constexpr,
    KH: tl.constexpr,
    D: tl.constexpr,
    QS0: tl.constexpr,
    QS1: tl.constexpr,
    QS2: tl.constexpr,
    KS0: tl.constexpr,
    KS1: tl.constexpr,
    KS2: tl.constexpr,
    QN: tl.constexpr,
    KN: tl.constexpr,
    BLOCK: tl.constexpr,
):
    i = tl.program_id(0) * BLOCK + tl.arange(0, BLOCK)
    is_q = i < QN
    j = tl.where(is_q, i, i - QN)
    heads = tl.where(is_q, QH, KH)
    token, head, dim = j // (heads * D), j // D % heads, j % D
    pair = (dim + D // 2) % D
    qoff = token * QS0 + head * QS1
    koff = token * KS0 + head * KS1
    q = tl.load(Q + qoff + dim * QS2, is_q & (i < QN + KN), other=0)
    qp = tl.load(Q + qoff + pair * QS2, is_q & (i < QN + KN), other=0)
    k = tl.load(K + koff + dim * KS2, ~is_q & (i < QN + KN), other=0)
    kp = tl.load(K + koff + pair * KS2, ~is_q & (i < QN + KN), other=0)
    x, y = tl.where(is_q, q, k).to(tl.float32), tl.where(is_q, qp, kp).to(tl.float32)
    c = tl.load(Cos + token * (D // 2) + dim % (D // 2), i < QN + KN, other=0).to(tl.float32)
    s = tl.load(Sin + token * (D // 2) + dim % (D // 2), i < QN + KN, other=0).to(tl.float32)
    # Eager rounds both products to FP16 before the final add/subtract.
    a = (x * c).to(tl.float16).to(tl.float32)
    b = (y * s).to(tl.float16).to(tl.float32)
    result = tl.where(dim < D // 2, a - b, a + b)
    tl.store(OQ + i, result, is_q & (i < QN + KN))
    tl.store(OK + i - QN, result, ~is_q & (i < QN + KN))


def rotate(query, key, cos, sin):
    oq = torch.empty(query.shape, device=query.device, dtype=query.dtype)
    ok = torch.empty(key.shape, device=key.device, dtype=key.dtype)
    _, heads, dim = query.shape
    _rotate[(triton.cdiv(query.numel() + key.numel(), 256),)](
        query,
        key,
        cos,
        sin,
        oq,
        ok,
        heads,
        key.shape[1],
        dim,
        *query.stride(),
        *key.stride(),
        query.numel(),
        key.numel(),
        256,
        enable_fp_fusion=False,
    )
    return oq, ok
