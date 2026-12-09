"""Activation-aware channel scaling and clipping for symmetric W4A16.

A local AWQ variant, not the external AutoAWQ checkpoint format. Search uses
linear reconstruction MSE; input inverses move to producer epilogues where safe,
retaining the original FP16 rounding. No calibration runs in inference.
"""

import hashlib
import json
from pathlib import Path

import torch
import torch.nn.functional as F
from safetensors.torch import load_file

from myvllm.layers.linear import LinearBase
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight
from myvllm.utils.experiment import model_identity

FORMAT = "minivllm-awq-symmetric-v1"


def sha256(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while block := stream.read(8 * 1024 * 1024):
            digest.update(block)
    return digest.hexdigest()


def scaled_input(x, inverse):
    return (x.float() * inverse.float()).half()


def reconstructed(weight, group):
    packed, scales = quantize_weight(weight, group)
    return dequantize_weight(packed, scales, weight.shape[1], group)


@torch.no_grad()
def search_scale(weight, x, group=128, grid=20):
    """Include identity; evaluate actual FP16 input scaling/weight reconstruction."""
    if grid < 1 or x.ndim != 2 or x.shape[0] < 1 or x.shape[1] != weight.shape[1]:
        raise ValueError("Invalid AWQ calibration shape/grid")
    if not torch.isfinite(x).all():
        raise ValueError("Calibration activations must be finite")
    original = F.linear(x, weight).float()
    activation = x.float().abs().mean(0).clamp_min(1e-4)
    history = []
    best = None
    for index in range(grid):
        ratio = index / grid
        scale = activation.pow(ratio)
        scale = (scale / (scale.max() * scale.min()).sqrt()).half()
        inverse = scale.float().reciprocal().half()
        candidate = (weight.float() * scale.float()).half()
        if not torch.isfinite(candidate).all() or not torch.isfinite(inverse).all():
            continue
        out = F.linear(scaled_input(x, inverse), reconstructed(candidate, group)).float()
        mse = (out - original).square().mean().item()
        history.append(dict(ratio=ratio, mse=mse))
        if best is None or mse < best[0]:
            best = mse, candidate, inverse, ratio
    if best is None:
        raise ValueError("No finite AWQ scale candidate")
    mse, weight, inverse, ratio = best
    return (
        weight,
        inverse,
        dict(ratio=ratio, scale_mse=mse, rtn_mse=history[0]["mse"], grid=history),
    )


@torch.no_grad()
def search_clip(weight, x, group=128, grid=10, batch=256):
    """Per-output/group clipping using sampled group-output MSE, then global guard.

    Q/K-containing merged projections must be excluded by the caller. Includes
    no clipping and trials at 0.95, ..., 0.55 of each group's abs maximum.
    """
    n, k = weight.shape
    if k % group or x.ndim != 2 or x.shape[1] != k or not 1 <= grid <= 10:
        raise ValueError("AWQ clipping needs aligned groups and a valid search grid")
    gx = x.float().reshape(-1, k // group, group)
    result = torch.empty_like(weight)
    for start in range(0, n, batch):
        w = weight[start : start + batch].float().reshape(-1, k // group, group)
        maximum = w.abs().amax(-1, keepdim=True)
        reference = torch.einsum("tgi,ogi->otg", gx, w)
        best_error = torch.full_like(maximum, float("inf"))
        best_bound = maximum.clone()
        for index in range(grid):
            bound = maximum * (1 - index * 0.05)
            clipped = w.clamp(-bound, bound).half().reshape(-1, k)
            rebuilt = reconstructed(clipped, group).float().reshape_as(w)
            actual = torch.einsum("tgi,ogi->otg", gx, rebuilt)
            error = (actual - reference).square().mean(1).unsqueeze(-1)
            better = error < best_error
            best_error = torch.minimum(best_error, error)
            best_bound = torch.where(better, bound, best_bound)
        result[start : start + batch] = w.clamp(-best_bound, best_bound).reshape(-1, k).half()
    # Independent groups' error minima need not minimize the summed linear output.
    # Retain the un-clipped candidate if cross-group correlations make it worse.
    reference = F.linear(x, weight).float()
    before = (F.linear(x, reconstructed(weight, group)).float() - reference).square().mean().item()
    after = (F.linear(x, reconstructed(result, group)).float() - reference).square().mean().item()
    return (result if after < before else weight), dict(
        accepted=after < before,
        before_mse=before,
        candidate_mse=after,
    )


@torch.no_grad()
def load_quantized_model(model, checkpoint, original_model, group=128, fuse_producers=True):
    """Validate artifact/model/format/all tensors before changing any module."""
    path = Path(checkpoint)
    manifest = json.loads((path / "calibration.json").read_text())
    from myvllm.layers.awq_asymmetric_reference import FORMAT as ASYMMETRIC_FORMAT

    asymmetric = manifest["format"] == ASYMMETRIC_FORMAT
    if manifest["format"] not in {FORMAT, ASYMMETRIC_FORMAT} or manifest["group_size"] != group:
        raise ValueError("AWQ artifact format/group mismatch")
    identity = model_identity(original_model)
    for key in ("weight_manifest_sha256", "metadata_sha256"):
        if identity[key] != manifest["model"][key]:
            raise ValueError(f"AWQ artifact belongs to a different checkpoint: {key}")
    if sha256(path / "weights.safetensors") != manifest["artifact_sha256"]:
        raise ValueError("AWQ artifact SHA256 mismatch")
    if asymmetric and manifest.get("zero_point") is not True:
        raise ValueError("Asymmetric AWQ requires explicit zero point format")
    tensors = load_file(str(path / "weights.safetensors"))
    suffixes = ("qweight", "weight_scales", "input_scales") + (
        ("weight_zero_points",) if asymmetric else ()
    )
    modules = {name: m for name, m in model.named_modules() if isinstance(m, LinearBase)}
    expected = {f"{name}.{suffix}" for name in modules for suffix in suffixes}
    if set(tensors) != expected:
        raise ValueError("AWQ tensor names do not match all model projections")
    for name, module in modules.items():
        if module.tp_size != 1 or module.weight is None or module.weight.dtype != torch.float16:
            raise ValueError("AWQ requires unquantized single-GPU FP16 linear weights")
        n, k = module.weight.shape
        p = (k + group - 1) // group * group
        specs = [
            ("qweight", (n, p // 2), torch.uint8),
            ("weight_scales", (n, p // group), torch.float16),
            ("input_scales", (k,), torch.float16),
        ]
        if asymmetric:
            specs.append(("weight_zero_points", (n, (p // group + 1) // 2), torch.uint8))
        for suffix, shape, dtype in specs:
            value = tensors[f"{name}.{suffix}"]
            if value.shape != shape or value.dtype != dtype:
                raise ValueError(f"AWQ tensor shape/dtype mismatch: {name}.{suffix}")
            if suffix in {"weight_scales", "input_scales"} and (
                not torch.isfinite(value).all() or not (value > 0).all()
            ):
                raise ValueError(f"AWQ scales must be finite and positive: {name}.{suffix}")
    size = 0
    for name, module in modules.items():
        for suffix in suffixes:
            value = tensors[f"{name}.{suffix}"].to(module.weight.device)
            module.register_buffer(suffix, value)
            size += value.numel() * value.element_size()
        module.weight_group_size = group
        module.register_parameter("weight", None)
    placement = fuse_producer_scales(model) if fuse_producers else []
    from myvllm.layers.rtn import init_awq_workspace

    workspace_bytes = init_awq_workspace(model)
    return dict(
        method="awq_asymmetric_w4a16" if asymmetric else "awq_symmetric_w4a16",
        zero_point=asymmetric,
        zero_point_bytes=sum(
            t.numel() for name, t in tensors.items() if name.endswith("weight_zero_points")
        ),
        group_size=group,
        quantized_layers=len(modules),
        persistent_quantized_bytes=size,
        dense_weight_shadow=False,
        shared_workspace_bytes=workspace_bytes,
        prefill_dequant_min_rows=512,
        workspace_limit_bytes=48 * 2**20,
        split_k_projections=[name for name, m in modules.items() if getattr(m, "_awq_split_k", 0)],
        artifact_sha256=manifest["artifact_sha256"],
        calibration_manifest_sha256=sha256(path / "calibration.json"),
        scale_placement=placement,
        producer_fused_projections=len(placement),
        inline_scaled_projections=len(modules) - len(placement),
    )


def fuse_producer_scales(model):
    """Move inverse scaling to single-consumer producer epilogues.

    Keep norm/gate weights and all packed artifact tensors unchanged. Preserving
    the original FP16 rounding avoids the numerical change of multiplying norm
    parameters or folding through SiLU/GQA. Unknown topologies retain inline
    scaling. Buffers alias the linear's inverse, so no storage is duplicated.
    """
    from myvllm.layers.activation import SiluAndMul
    from myvllm.layers.layernorm import RMSNorm
    from myvllm.models.llama import LlamaForCausalLM
    from myvllm.models.qwen3 import Qwen3ForCausalLM

    if not isinstance(model, (LlamaForCausalLM, Qwen3ForCausalLM)):
        return []
    blocks = model.model.layers
    placement = []
    for index, block in enumerate(blocks):
        specs = (
            ("input_layernorm", block.input_layernorm, block.self_attn.qkv_projection),
            ("post_attention_layernorm", block.post_attention_layernorm, block.mlp.gate_up),
            ("mlp.activation", block.mlp.activation, block.mlp.down_proj),
        )
        for name, producer, linear in specs:
            if not isinstance(producer, (RMSNorm, SiluAndMul)):
                continue
            inverse = linear.input_scales
            if producer.output_scales is not None:
                raise ValueError("AWQ producer is already scaled")
            producer.output_scales = inverse
            linear.input_scale_fused = True
            placement.append(dict(layer=index, producer=name))
    return placement
