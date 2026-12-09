"""W4A16 linears with fused decode and a bounded shared prefill workspace."""

import torch
import triton
import triton.language as tl


@triton.jit
def _packed_offset(n, k, P: tl.constexpr, NT: tl.constexpr, KT: tl.constexpr):
    if NT == 1:
        return n * (P // 2) + k // 2
    elif KT:
        return (
            (n // NT) * (P // 2) * NT
            + (k // KT) * NT * (KT // 2)
            + (n % NT) * (KT // 2)
            + (k % KT) // 2
        )
    else:
        return (n // NT) * (P // 2) * NT + (k // 2) * NT + n % NT


@triton.jit
def _gemv(
    X,
    W,
    S,
    Y,
    Bias,
    K: tl.constexpr,
    N: tl.constexpr,
    P: tl.constexpr,
    GROUP: tl.constexpr,
    XS: tl.constexpr,
    BIAS: tl.constexpr,
    TILE: tl.constexpr,
    InputScale=None,
    SCALE_INPUT: tl.constexpr = False,
    ZeroPoints=None,
    ASYMMETRIC: tl.constexpr = False,
    N_TILE: tl.constexpr = 1,
    K_TILE: tl.constexpr = 0,
):
    row, output = tl.program_id(0), tl.program_id(1)
    k = tl.arange(0, TILE)
    byte = tl.load(W + _packed_offset(output, k, P, N_TILE, K_TILE), k < K, other=0).to(tl.int32)
    raw = (byte >> ((k % 2) * 4)) & 15
    if ASYMMETRIC:
        g = k // GROUP
        zp = tl.load(ZeroPoints + output * tl.cdiv(P // GROUP, 2) + g // 2, k < K, other=0).to(
            tl.int32
        )
        code = raw - ((zp >> ((g % 2) * 4)) & 15)
    else:
        code = raw - 8
    scale = tl.load(S + output * (P // GROUP) + k // GROUP, k < K, other=0)
    weight = (code.to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
    x = tl.load(X + row * XS + k, k < K, other=0)
    if SCALE_INPUT:
        inverse = tl.load(InputScale + k, k < K, other=0)
        x = (x.to(tl.float32) * inverse.to(tl.float32)).to(tl.float16)
    value = tl.sum(x.to(tl.float32) * weight.to(tl.float32), 0)
    if BIAS:
        value += tl.load(Bias + output).to(tl.float32)
    tl.store(Y + row * N + output, value)


@triton.jit
def _gemm(
    X,
    W,
    S,
    Y,
    Bias,
    M: tl.constexpr,
    N: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    GROUP: tl.constexpr,
    XS: tl.constexpr,
    BIAS: tl.constexpr,
    BM: tl.constexpr,
    BN: tl.constexpr,
    BK: tl.constexpr,
    InputScale=None,
    SCALE_INPUT: tl.constexpr = False,
    ZeroPoints=None,
    ASYMMETRIC: tl.constexpr = False,
    N_TILE: tl.constexpr = 1,
    K_TILE: tl.constexpr = 0,
    PART_K: tl.constexpr = 0,
):
    m = tl.program_id(0) * BM + tl.arange(0, BM)
    n = tl.program_id(1) * BN + tl.arange(0, BN)
    kk = tl.arange(0, BK)
    acc = tl.zeros((BM, BN), tl.float32)
    for start in range(tl.cdiv(PART_K if PART_K else K, BK)):
        k = start * BK + kk
        if PART_K:
            k += tl.program_id(2) * PART_K
        x = tl.load(X + m[:, None] * XS + k[None, :], (m[:, None] < M) & (k[None, :] < K), other=0)
        if SCALE_INPUT:
            inverse = tl.load(InputScale + k, k < K, other=0)
            x = (x.to(tl.float32) * inverse[None, :].to(tl.float32)).to(tl.float16)
        byte = tl.load(
            W + _packed_offset(n[None, :], k[:, None], P, N_TILE, K_TILE),
            (n[None, :] < N) & (k[:, None] < K),
            other=0,
        ).to(tl.int32)
        raw = (byte >> ((k[:, None] % 2) * 4)) & 15
        if ASYMMETRIC:
            g = k // GROUP
            zp = tl.load(
                ZeroPoints + n[None, :] * tl.cdiv(P // GROUP, 2) + g[:, None] // 2,
                (n[None, :] < N) & (k[:, None] < K),
                other=0,
            ).to(tl.int32)
            code = raw - ((zp >> ((g[:, None] % 2) * 4)) & 15)
        else:
            code = raw - 8
        scale = tl.load(
            S + n[None, :] * (P // GROUP) + k[:, None] // GROUP,
            (n[None, :] < N) & (k[:, None] < K),
            other=0,
        )
        weight = (code.to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
        acc += tl.dot(x, weight)
    if BIAS and not PART_K:
        acc += tl.load(Bias + n, n < N, other=0)[None, :].to(tl.float32)
    offset = m[:, None] * N + n[None, :]
    if PART_K:
        offset += tl.program_id(2) * M * N
    tl.store(Y + offset, acc, (m[:, None] < M) & (n[None, :] < N))


@triton.jit
def _gemm_reduce(
    Partial,
    Y,
    Bias,
    M: tl.constexpr,
    N: tl.constexpr,
    SPLITS: tl.constexpr,
    BIAS: tl.constexpr,
    TILE: tl.constexpr,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    s = tl.arange(0, SPLITS)
    values = tl.load(Partial + s[:, None] * M * N + i[None, :], i[None, :] < M * N, other=0)
    value = tl.sum(values, 0)
    if BIAS:
        value += tl.load(Bias + i % N, i < M * N, other=0).to(tl.float32)
    tl.store(Y + i, value, i < M * N)


@triton.jit
def _dequantize_weight(
    W,
    S,
    ZeroPoints,
    Y,
    N: tl.constexpr,
    K: tl.constexpr,
    P: tl.constexpr,
    GROUP: tl.constexpr,
    ASYMMETRIC: tl.constexpr,
    TILE: tl.constexpr,
    N_TILE: tl.constexpr = 1,
    K_TILE: tl.constexpr = 0,
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    if N_TILE > 1 and K_TILE:
        # One CTA consumes 8 adjacent output rows within a 128-input tile.
        # Keep both packed reads and dense stores local to the blocked layout.
        local = tl.arange(0, TILE)
        n = (tl.program_id(0) // tl.cdiv(K, 128)) * 8 + local // 128
        k = (tl.program_id(0) % tl.cdiv(K, 128)) * 128 + local % 128
        valid = (n < N) & (k < K)
    else:
        n, k = i // K, i % K
        valid = i < N * K
    byte = tl.load(W + _packed_offset(n, k, P, N_TILE, K_TILE), valid, other=0).to(tl.int32)
    code = (byte >> ((k % 2) * 4)) & 15
    if ASYMMETRIC:
        g = k // GROUP
        zp = tl.load(ZeroPoints + n * tl.cdiv(P // GROUP, 2) + g // 2, valid, other=0).to(tl.int32)
        code -= (zp >> ((g % 2) * 4)) & 15
    else:
        code -= 8
    scale = tl.load(S + n * (P // GROUP) + k // GROUP, valid, other=0)
    weight = (code.to(tl.float32) * scale.to(tl.float32)).to(tl.float16)
    tl.store(Y + n * K + k, weight, valid)


@triton.jit
def _awq_scale_rows(
    X, Inverse, Y, M: tl.constexpr, K: tl.constexpr, XS: tl.constexpr, TILE: tl.constexpr
):
    i = tl.program_id(0) * TILE + tl.arange(0, TILE)
    k = i % K
    x = tl.load(X + (i // K) * XS + k, i < M * K, other=0)
    inverse = tl.load(Inverse + k, i < M * K, other=0)
    tl.store(Y + i, (x.to(tl.float32) * inverse.to(tl.float32)).to(tl.float16), i < M * K)


def init_awq_workspace(model):
    """Share at most 48 MiB across eligible projections; never cache layer weights."""
    from myvllm.layers.linear import LinearBase

    modules = [
        (name, m)
        for name, m in model.named_modules()
        if isinstance(m, LinearBase)
        and m.weight is None
        and m.qweight.is_cuda
        and min(m.qweight.shape[0], m.input_scales.numel()) >= 2048
        and m.weight_group_size == 128
    ]
    if not modules:
        return 0
    capacity = min(
        max(m.qweight.shape[0] * m.input_scales.numel() for _, m in modules), 48 * 2**20 // 2
    )
    workspace = torch.empty(capacity, dtype=torch.float16, device=modules[0][1].qweight.device)
    model.register_buffer("_awq_workspace", workspace, persistent=False)
    for name, module in modules:
        module._awq_workspace = workspace
        # Broad split-K dispatch failed the fixed-history model error budget.
        # Keep only independently checked projection roles; producer fusion
        # changes must not accidentally change which roles use split-K.
        asymmetric = hasattr(module, "weight_zero_points")
        module._awq_split_k = (
            4
            if (
                (asymmetric and name.endswith("self_attn.qkv_projection"))
                or (not asymmetric and name.endswith("self_attn.o_proj"))
            )
            else 0
        )
    return workspace.numel() * workspace.element_size()


def linear(
    x,
    packed,
    scales,
    group_size,
    bias=None,
    input_scales=None,
    zero_points=None,
    workspace=None,
    split_k=0,
    vl_prefill=False,
    weight_layout="row",
    prefill_kernel=False,
):
    if x.dtype != torch.float16 or not x.is_cuda:
        raise ValueError("W4A16 requires CUDA FP16 activations")
    if x.ndim != 2 or x.stride(1) != 1:
        raise ValueError("W4A16 requires a 2D activation with contiguous input channels")
    m, k = x.shape
    if input_scales is not None and (
        input_scales.shape != (k,)
        or input_scales.dtype != torch.float16
        or input_scales.device != x.device
        or not input_scales.is_contiguous()
    ):
        raise ValueError("AWQ input scales must be contiguous FP16 input-channel scales")
    if group_size not in (32, 64, 128) or k < 1:
        raise ValueError("Invalid RTN input/group size")
    if (
        packed.ndim != 2
        or scales.ndim != 2
        or packed.dtype != torch.uint8
        or scales.dtype != torch.float16
        or not packed.is_contiguous()
        or not scales.is_contiguous()
        or packed.device != x.device
        or scales.device != x.device
    ):
        raise ValueError(
            "RTN needs contiguous uint8 weights and FP16 scales on the activation device"
        )
    n, half_p = packed.shape
    nt, kt = 1, 0
    if weight_layout != "row":
        from myvllm.layers.w4_layout import layout_spec

        nt, kt = layout_spec(weight_layout, n, half_p * 2)
    padded = triton.cdiv(k, group_size) * group_size
    if n < 1 or half_p * 2 != padded or tuple(scales.shape) != (n, padded // group_size):
        raise ValueError("Packed RTN shape does not match activation/group size")
    if zero_points is not None and (
        zero_points.dtype != torch.uint8
        or zero_points.device != x.device
        or not zero_points.is_contiguous()
        or tuple(zero_points.shape) != (n, triton.cdiv(padded // group_size, 2))
    ):
        raise ValueError("AWQ zero points must be packed contiguous uint8 group nibbles")
    if bias is not None and (
        tuple(bias.shape) != (n,)
        or bias.dtype != x.dtype
        or bias.device != x.device
        or not bias.is_contiguous()
    ):
        raise ValueError("RTN bias must match output channels, dtype and device")
    if workspace is not None and (
        workspace.dtype != x.dtype
        or workspace.device != x.device
        or workspace.ndim != 1
        or not workspace.is_contiguous()
    ):
        raise ValueError("AWQ workspace must be flat contiguous CUDA FP16 on the activation device")
    if split_k not in (0, 4):
        raise ValueError("AWQ split-K must be disabled or use four partitions")
    y = torch.empty((m, n), device=x.device, dtype=x.dtype)
    if not m:
        return y
    if workspace is not None and group_size == 128 and min(n, k) >= 2048:
        dense_min_rows = 512
        if vl_prefill and zero_points is None:
            # Real Qwen3-VL-2B shapes, measured including unpack costs. GateUp
            # remains fused: eagerly unpacking its 48 MiB matrix regressed.
            if (n, k) == (2048, 2048) and input_scales is not None:
                # Unfused control/ablation. VL's attention producer normally
                # applies this inverse, leaving the O path at its 512 default.
                dense_min_rows = 128
            elif (n, k) == (2048, 6144) and input_scales is None:
                # At 129 rows BM=128 doubles the fused grid's M tiles; the
                # measured dense crossover occurs immediately after 128.
                dense_min_rows = 129
        if (
            prefill_kernel
            and zero_points is None
            and group_size == 128
            and nt == 1
            and input_scales is None
            and (n, k) == (2048, 6144)
        ):
            # Independently measured crossover; reconstruct on every call into
            # the existing bounded workspace, never retain dense layer weights.
            dense_min_rows = 129
        if m >= dense_min_rows and n * k <= workspace.numel():
            dense = workspace[: n * k].view(n, k)
            dequant_blocks = (
                (n // 8) * triton.cdiv(k, 128) if nt > 1 and kt else triton.cdiv(n * k, 1024)
            )
            _dequantize_weight[(dequant_blocks,)](
                packed,
                scales,
                zero_points,
                dense,
                n,
                k,
                padded,
                group_size,
                zero_points is not None,
                1024,
                N_TILE=nt,
                K_TILE=kt,
            )
            if input_scales is not None:
                scaled = torch.empty((m, k), dtype=x.dtype, device=x.device)
                _awq_scale_rows[(triton.cdiv(m * k, 1024),)](
                    x,
                    input_scales,
                    scaled,
                    m,
                    k,
                    x.stride(0),
                    1024,
                )
            else:
                scaled = x
            # Consumed before the next projection overwrites the shared buffer
            # on the engine's single stream; no per-layer dense copy survives.
            return torch.nn.functional.linear(scaled, dense, bias)
        if 3 <= m <= 8 and n <= 4096 and split_k:
            splits = split_k
            needed = splits * m * n * 2  # FP32 partials viewed from FP16 storage.
            if needed <= workspace.numel():
                partial = workspace[:needed].view(torch.float32)
                bn = 16 if zero_points is not None and k <= 2048 else 32
                warps = 2 if bn == 16 else 4
                part_k = triton.cdiv(k, splits * group_size) * group_size
                _gemm[(1, triton.cdiv(n, bn), splits)](
                    x,
                    packed,
                    scales,
                    partial,
                    None,
                    m,
                    n,
                    k,
                    padded,
                    group_size,
                    x.stride(0),
                    False,
                    16,
                    bn,
                    128,
                    num_warps=warps,
                    num_stages=1,
                    InputScale=input_scales,
                    SCALE_INPUT=input_scales is not None,
                    ZeroPoints=zero_points,
                    ASYMMETRIC=zero_points is not None,
                    PART_K=part_k,
                    N_TILE=nt,
                    K_TILE=kt,
                )
                _gemm_reduce[(triton.cdiv(m * n, 256),)](
                    partial,
                    y,
                    bias,
                    m,
                    n,
                    splits,
                    bias is not None,
                    256,
                )
                return y
    # Scalar GEMV wins at one/two rows. Batched rows reuse reconstructed
    # weights through Tensor Core tiles instead of launching M*N reductions.
    if m <= 2 and k <= 16384:
        _gemv[(m, n)](
            x,
            packed,
            scales,
            y,
            bias,
            k,
            n,
            half_p * 2,
            group_size,
            x.stride(0),
            bias is not None,
            triton.next_power_of_2(k),
            num_warps=4,
            InputScale=input_scales,
            SCALE_INPUT=input_scales is not None,
            ZeroPoints=zero_points,
            ASYMMETRIC=zero_points is not None,
            N_TILE=nt,
            K_TILE=kt,
        )
    else:
        bm = min(128, max(16, triton.next_power_of_2(m)))
        small = m <= 8
        bn = 64 if not small or n >= 4096 else 32
        bk = 128 if small and n >= 4096 else 64
        stages = 2 if bk == 128 else 1
        warps = 4
        if input_scales is not None and m >= 128:
            # Inline AWQ scale conversion increases register pressure. Narrow N
            # and a deeper K tile eliminate local allocation on tested O shapes.
            bn, bk, stages = 32, 128, 2
        if (
            vl_prefill
            and zero_points is None
            and group_size == 128
            and (m, n, k) == (128, 4096, 2048)
            and input_scales is None
        ):
            bn, bk, stages = 32, 64, 2
        if (
            prefill_kernel
            and zero_points is None
            and group_size == 128
            and nt == 1
            and input_scales is None
            and m < 512
        ):
            if (n, k) == (12288, 2048) and m >= 128:
                # Same arithmetic and row layout; overlap loads with MMA.
                stages = 2
            elif (n, k) == (2048, 6144) and m >= 64:
                # BN32 + stages2: 168 registers and zero local allocation at
                # M128, unlike BN64 + stages2 (255 registers, 8 local bytes).
                bn, bk, stages = 32, 64, 2
        if zero_points is not None:
            # Extra group-zero decoding changes register/liveness pressure.
            # Real-shape ablation: narrow N avoids large-BM local allocation;
            # small batches benefit from BK=128, inline scales need 2 stages.
            if small:
                bn, bk, stages = 32, 128, 2 if input_scales is not None else 1
            elif input_scales is None or m < 128:
                bn, bk, stages = (
                    32,
                    128 if input_scales is None and k <= 1024 and m >= 128 else 64,
                    1,
                )
            if group_size == 128:
                # Confirmed on real packed projections, with interleaved timings.
                # Narrow decode tiles trade output reuse for lower resource use;
                # long input reductions need a deeper pipeline. Keep GEMV and
                # the unmeasured intermediate-M/group configurations unchanged.
                if small and input_scales is not None:
                    bn, bk, stages, warps = 16, 128, 1, 2
                elif small and n <= 4096 and k <= 2048:
                    bn, bk = 16, 128
                    stages, warps = (1, 2) if k <= 1024 else (2, 4)
                elif m >= 128 and input_scales is None:
                    if n >= 4096:
                        bn, bk, stages = 64, 128, 1
                    elif k >= 4096:
                        bn, bk, stages = 32, 128, 2
        _gemm[(triton.cdiv(m, bm), triton.cdiv(n, bn))](
            x,
            packed,
            scales,
            y,
            bias,
            m,
            n,
            k,
            half_p * 2,
            group_size,
            x.stride(0),
            bias is not None,
            bm,
            bn,
            bk,
            num_warps=warps,
            num_stages=stages,
            InputScale=input_scales,
            SCALE_INPUT=input_scales is not None,
            ZeroPoints=zero_points,
            ASYMMETRIC=zero_points is not None,
            N_TILE=nt,
            K_TILE=kt,
        )
    return y


@torch.no_grad()
def quantize_model(model, group_size=128):
    from myvllm.layers.linear import LinearBase
    from myvllm.layers.rtn_reference import quantize_weight

    layers = 0
    dense_bytes = packed_bytes = scale_bytes = 0
    for module in model.modules():
        if not isinstance(module, LinearBase):
            continue
        if module.tp_size != 1:
            raise ValueError("RTN W4A16 currently supports a single GPU")
        if module.weight is None:
            raise ValueError("Linear layer is already quantized")
        dense_bytes += module.weight.numel() * module.weight.element_size()
        packed, scales = quantize_weight(module.weight, group_size)
        module.register_buffer("qweight", packed)
        module.register_buffer("weight_scales", scales)
        module.weight_group_size = group_size
        module.register_parameter("weight", None)
        packed_bytes += packed.numel()
        scale_bytes += scales.numel() * scales.element_size()
        layers += 1
    return dict(
        method="rtn_w4a16",
        group_size=group_size,
        quantized_layers=layers,
        original_linear_bytes=dense_bytes,
        packed_bytes=packed_bytes,
        scale_bytes=scale_bytes,
        persistent_quantized_bytes=packed_bytes + scale_bytes,
        dense_weight_shadow=False,
    )


def model_weight_bytes(model):
    """Learned floating parameters plus packed linear buffers, excluding RoPE/KV."""
    # Producer epilogues alias input scales. Filter names before deduplicating,
    # since named_buffers() may otherwise visit the producer alias first.
    learned = {
        id(b): b
        for name, b in model.named_buffers(remove_duplicate=False)
        if name.endswith(("qweight", "weight_scales", "input_scales", "weight_zero_points"))
    }
    return sum(p.numel() * p.element_size() for p in model.parameters()) + sum(
        b.numel() * b.element_size() for b in learned.values()
    )
