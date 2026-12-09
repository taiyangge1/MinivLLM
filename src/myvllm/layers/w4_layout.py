"""Lossless runtime storage permutations; checkpoint bytes remain canonical.

Scales and zero points stay row major. Shapes remain logical [N, padded_K/2];
consumers must explicitly use the matching layout when interpreting storage.
"""

import torch

LAYOUTS = {"row": (1, 0), "n8k128": (8, 128), "n32k128": (32, 128), "n32": (32, 0)}


def layout_spec(layout, n, padded_k):
    if layout not in LAYOUTS:
        raise ValueError(f"Unknown W4 weight layout: {layout}")
    nt, kt = LAYOUTS[layout]
    if n % nt or (kt and padded_k % kt):
        raise ValueError("W4 layout tiles must divide output channels and padded K")
    return nt, kt


def repack(packed, layout, *, inverse=False):
    """Reorder existing packed bytes exactly; never dequantize or re-quantize."""
    if packed.ndim != 2 or packed.dtype != torch.uint8 or not packed.is_contiguous():
        raise ValueError("Expected contiguous two-dimensional uint8 packed weights")
    n, half_k = packed.shape
    nt, kt = layout_spec(layout, n, half_k * 2)
    if nt == 1:
        return packed
    if kt:
        if inverse:
            result = packed.view(n // nt, half_k * 2 // kt, nt, kt // 2).permute(0, 2, 1, 3)
        else:
            result = packed.view(n // nt, nt, half_k * 2 // kt, kt // 2).permute(0, 2, 1, 3)
    else:
        if inverse:
            result = packed.view(n // nt, half_k, nt).transpose(1, 2)
        else:
            result = packed.view(n // nt, nt, half_k).transpose(1, 2)
    return result.contiguous().view(n, half_k)


@torch.no_grad()
def repack_model(model, layout):
    """Repack once before graph capture; replace bytes, never keep a second copy.

    This is a runtime format only. AWQ checkpoint tensors remain row-major and
    must be loaded through the normal validated artifact loader before repacking.
    A second call is rejected: reinterpreting already blocked bytes is unsafe.
    """
    from time import perf_counter

    from myvllm.layers.linear import LinearBase

    if layout not in LAYOUTS:
        raise ValueError(f"Unknown W4 weight layout: {layout}")
    modules = [m for m in model.modules() if isinstance(m, LinearBase) and m.weight is None]
    for m in modules:
        if getattr(m, "_w4_weight_layout", "row") != "row":
            raise ValueError("Weight layout is already repacked")
        layout_spec(layout, m.qweight.shape[0], m.qweight.shape[1] * 2)
    device = modules[0].qweight.device if modules else None
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    start = perf_counter()
    size = sum(m.qweight.numel() for m in modules)
    for m in modules:
        m.qweight = repack(m.qweight, layout)
        m._w4_weight_layout = layout
    if device is not None and device.type == "cuda":
        torch.cuda.synchronize(device)
    return dict(
        layout=layout,
        layers=len(modules),
        seconds=perf_counter() - start,
        packed_bytes_before=size,
        packed_bytes_after=sum(m.qweight.numel() for m in modules),
        second_packed_copy=False,
        checkpoint_layout="row",
        scales_layout="row",
        zero_points_layout="row",
    )
