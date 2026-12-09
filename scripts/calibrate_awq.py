"""Offline symmetric/asymmetric AWQ calibration on the pinned training subset."""

import argparse
import hashlib
import json
import time
from contextlib import nullcontext
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from myvllm.layers import awq
from myvllm.layers.awq import FORMAT, scaled_input, search_clip, search_scale, sha256
from myvllm.layers.awq_asymmetric_reference import (
    FORMAT as ASYMMETRIC_FORMAT,
)
from myvllm.layers.awq_asymmetric_reference import (
    dequantize_weight as asymmetric_dequantize,
)
from myvllm.layers.awq_asymmetric_reference import (
    quantize_weight as asymmetric_quantize,
)
from myvllm.layers.rtn_reference import quantize_weight
from myvllm.utils.experiment import ROOT, collect_metadata


@torch.inference_mode()
def calibrate(model_path, output, sequence_length=128, samples_per_text=16, asymmetric=False):
    def rebuild(weight, group):
        packed, scales, zeros = asymmetric_quantize(weight, group)
        return asymmetric_dequantize(packed, scales, zeros, weight.shape[1], group)

    # The search and both clipping guards must use the exported quantizer.
    context = patch.object(awq, "reconstructed", rebuild) if asymmetric else nullcontext()
    with context:
        return _calibrate(model_path, output, sequence_length, samples_per_text, asymmetric)


@torch.inference_mode()
def _calibrate(model_path, output, sequence_length, samples_per_text, asymmetric):
    begin = time.perf_counter()
    torch.manual_seed(939)
    tokenizer = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            model_path,
            torch_dtype=torch.float16,
            attn_implementation="eager",
            local_files_only=True,
        )
        .eval()
        .cuda()
    )
    model.config.use_cache = False
    data = ROOT / "benchmarks/data/calibration.jsonl"
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    assert len(rows) == 32 and all(row["split"] == "train" for row in rows)
    features = {}
    handles = []
    suffixes = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")
    for name, module in model.named_modules():
        if name.endswith(suffixes):
            features[name] = []

            def hook(mod, args, key=name):
                x = args[0].reshape(-1, args[0].shape[-1])
                indices = torch.linspace(
                    0, x.shape[0] - 1, min(samples_per_text, x.shape[0]), device=x.device
                ).long()
                features[key].append(x[indices].cpu())

            handles.append(module.register_forward_pre_hook(hook))
    token_rows = []
    try:
        for row in rows:
            ids = tokenizer.encode(row["text"], add_special_tokens=False)[:sequence_length]
            token_rows.append(
                dict(
                    id=row["id"],
                    tokens=len(ids),
                    sha256=hashlib.sha256(json.dumps(ids).encode()).hexdigest(),
                )
            )
            model.model(torch.tensor([ids], device="cuda"), use_cache=False)
    finally:
        for handle in handles:
            handle.remove()
    features = {name: torch.cat(values) for name, values in features.items()}
    tensors, results = {}, []
    for index, block in enumerate(model.model.layers):
        prefix = f"model.layers.{index}"
        specs = [
            (
                "self_attn.qkv_projection",
                "self_attn.q_proj",
                [block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj],
                False,
            ),
            ("self_attn.o_proj", "self_attn.o_proj", [block.self_attn.o_proj], True),
            ("mlp.gate_up", "mlp.gate_proj", [block.mlp.gate_proj, block.mlp.up_proj], True),
            ("mlp.down_proj", "mlp.down_proj", [block.mlp.down_proj], True),
        ]
        for target, feature, linears, clip in specs:
            name = prefix + "." + target
            x = features.pop(prefix + "." + feature).cuda()
            weight = torch.cat([m.weight for m in linears]).contiguous()
            candidate, inverse, stats = search_scale(weight, x)
            if clip:
                # Evenly spread token subset for group clipping; scale search uses all rows.
                indices = torch.linspace(
                    0, x.shape[0] - 1, min(64, x.shape[0]), device=x.device
                ).long()
                clipped, clip_stats = search_clip(candidate, scaled_input(x[indices], inverse))
                # Guard clipping against original unscaled output on all collected rows.
                ref = torch.nn.functional.linear(x, weight).float()
                from myvllm.layers.awq import reconstructed

                out = torch.nn.functional.linear(
                    scaled_input(x, inverse), reconstructed(clipped, 128)
                ).float()
                final_mse = (out - ref).square().mean().item()
                accepted = final_mse < stats["scale_mse"]
                if accepted:
                    candidate = clipped
                stats["clip"] = clip_stats | dict(
                    full_rows_accepted=accepted, full_rows_mse=final_mse
                )
            if asymmetric:
                packed, scales, zeros = asymmetric_quantize(candidate)
                tensors[name + ".weight_zero_points"] = zeros.cpu()
                rebuilt = asymmetric_dequantize(packed, scales, zeros, candidate.shape[1])
            else:
                from myvllm.layers.rtn_reference import dequantize_weight

                packed, scales = quantize_weight(candidate)
                rebuilt = dequantize_weight(packed, scales, candidate.shape[1])
            if not torch.equal(rebuilt, awq.reconstructed(candidate, 128)):
                raise RuntimeError(f"Packed export changed calibration reconstruction: {name}")
            tensors[name + ".qweight"] = packed.cpu()
            tensors[name + ".weight_scales"] = scales.cpu()
            tensors[name + ".input_scales"] = inverse.cpu()
            results.append(
                dict(
                    name=name,
                    shape=list(weight.shape),
                    calibration_rows=x.shape[0],
                    reconstruction_bitwise_equal=True,
                    **stats,
                )
            )
            print(
                name,
                "ratio",
                stats["ratio"],
                "RTN MSE",
                stats["rtn_mse"],
                "scaled MSE",
                stats["scale_mse"],
                flush=True,
            )
            del x, weight, candidate, packed, scales, rebuilt
        # All activations were captured with the independent floating HF model.
        # Release completed HF block weights; no quantized model propagation is claimed.
        block.cpu()
    output.mkdir(parents=True, exist_ok=True)
    encoding = ASYMMETRIC_FORMAT if asymmetric else FORMAT
    save_file(tensors, str(output / "weights.safetensors"), metadata={"format": encoding})
    metadata = collect_metadata(model_path)
    manifest = dict(
        format=encoding,
        group_size=128,
        bits=4,
        zero_point=asymmetric,
        model=metadata["model"],
        metadata=metadata,
        calibration_sha256=sha256(data),
        calibration_samples=token_rows,
        policy=dict(
            sequence_length=sequence_length,
            samples_per_text=samples_per_text,
            scale_grid=20,
            clip_grid=10,
            clip_tokens=64,
            seed=939,
            objective="per-merged-linear FP16 reconstruction MSE",
            qkv_clipping=False,
            input_inverse_fused=True,
            floating_hf_features=True,
        ),
        layers=results,
        artifact_sha256=sha256(output / "weights.safetensors"),
        elapsed_seconds=time.perf_counter() - begin,
    )
    (output / "calibration.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    return manifest


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--asymmetric", action="store_true")
    args = parser.parse_args()
    calibrate(args.model, args.output, asymmetric=args.asymmetric)


if __name__ == "__main__":
    main()
