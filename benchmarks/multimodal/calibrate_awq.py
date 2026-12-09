"""Recalibrate native W4A16 on held-out-from-eval real images and texts.

Uses independent floating HF visual + decoder activations including assistant
answers. Never imports or reuses text-model AWQ parameters.
"""

import argparse
import hashlib
import json
import time
from pathlib import Path

import torch
from safetensors.torch import save_file

from myvllm.layers import awq
from myvllm.layers.awq import FORMAT, scaled_input, search_clip, search_scale, sha256
from myvllm.layers.rtn_reference import quantize_weight
from myvllm.multimodal.inputs import MultimodalRequest, load_processor, processor_inputs
from myvllm.utils.experiment import ROOT, collect_metadata


@torch.inference_mode()
def calibrate(model_path, output):
    from transformers import Qwen3VLForConditionalGeneration

    torch.set_num_threads(4)
    begin = time.perf_counter()
    torch.manual_seed(939)
    processor = load_processor(model_path)
    model = (
        Qwen3VLForConditionalGeneration.from_pretrained(
            model_path, dtype=torch.float16, attn_implementation="sdpa", local_files_only=True
        )
        .eval()
        .cuda()
    )
    from myvllm.multimodal.model import GemvPatchEmbed

    original_patch = model.model.visual.patch_embed
    fast_patch = GemvPatchEmbed(model.config.vision_config).to(device="cuda", dtype=torch.float16)
    fast_patch.load_state_dict(original_patch.state_dict())
    fast_patch.eval()
    model.model.visual.patch_embed = fast_patch
    patch_checks = []
    data = ROOT / "benchmarks/multimodal/data_real/calibration.jsonl"
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    features, handles = {}, []
    suffixes = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")
    selected = None
    for name, module in model.model.language_model.named_modules():
        if name.endswith(suffixes):
            key = "model." + name
            features[key] = []

            def hook(mod, args, key=key):
                x = args[0].reshape(-1, args[0].shape[-1])
                features[key].append(x[selected].cpu())

            handles.append(module.register_forward_pre_hook(hook))
    token_rows = []
    try:
        for row in rows:
            if row.get("image") is not None and sha256(ROOT / row["image"]) != row["image_sha256"]:
                raise ValueError("Calibration image hash changed")
            inputs = processor_inputs(
                processor,
                MultimodalRequest(
                    row["text"], ROOT / row["image"] if row.get("image") is not None else None
                ),
            )
            # Prompt already contains the assistant start; append actual training answer.
            answer = processor.tokenizer.encode(row["answer"], add_special_tokens=False)
            inputs["input_ids"] = torch.cat([inputs["input_ids"], torch.tensor([answer])], dim=1)
            inputs["attention_mask"] = torch.ones_like(inputs["input_ids"])
            ids = inputs["input_ids"][0]
            if ids.numel() > 512:
                raise ValueError("Refuse to truncate real-image tokens")
            visual = torch.where(ids == model.config.image_token_id)[0]
            # Half the sampled rows explicitly cover image positions; the rest
            # span text + answer. All hooks see the same physical token rows.
            selected = torch.linspace(
                0, len(ids) - 1, min(8 if len(visual) else 16, len(ids))
            ).long()
            if len(visual):
                selected = torch.cat(
                    [selected, visual[torch.linspace(0, len(visual) - 1, 8).long()]]
                ).unique()
            selected = selected.cuda()
            token_rows.append(
                dict(
                    id=row["id"],
                    tokens=len(ids),
                    sha256=hashlib.sha256(json.dumps(ids.tolist()).encode()).hexdigest(),
                    image_sha256=row.get("image_sha256"),
                    image_tokens=len(visual),
                    sampled_visual_rows=int(
                        (ids[selected.cpu()] == model.config.image_token_id).sum()
                    ),
                    image_grid=inputs.get("image_grid_thw", torch.empty(0)).tolist(),
                )
            )
            if "pixel_values" in inputs:
                patches = inputs["pixel_values"][:4].to(device="cuda", dtype=torch.float16)
                reference_patch = original_patch(patches)
                actual_patch = fast_patch(patches)
                if not torch.equal(reference_patch, actual_patch):
                    raise ValueError("Floating patch acceleration changed calibration values")
                patch_checks.append(
                    dict(id=row["id"], checked_patches=len(patches), bitwise_equal=True)
                )
            model.model(**{k: v.to("cuda") for k, v in inputs.items()}, use_cache=False)
            print(
                "Captured", row["id"], len(ids), "tokens", len(visual), "image tokens", flush=True
            )
    finally:
        for handle in handles:
            handle.remove()
    features = {name: torch.cat(values) for name, values in features.items()}
    tensors, results = {}, []
    for index, block in enumerate(model.model.language_model.layers):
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
    encoding = FORMAT
    save_file(tensors, str(output / "weights.safetensors"), metadata={"format": encoding})
    metadata = collect_metadata(model_path)
    manifest = dict(
        format=encoding,
        group_size=128,
        bits=4,
        zero_point=False,
        model=metadata["model"],
        metadata=metadata,
        scope="qwen3_vl_language_decoder_real_images",
        calibration_file=str(data.resolve()),
        calibration_images=sum(r.get("image") is not None for r in rows),
        calibration_sha256=sha256(data),
        calibration_samples=token_rows,
        policy=dict(
            max_expanded_tokens=512,
            samples_per_record=16,
            scale_grid=20,
            clip_grid=10,
            clip_tokens=64,
            seed=939,
            objective="per-merged-linear FP16 reconstruction MSE",
            qkv_clipping=False,
            input_inverse_fused=True,
            floating_hf_features=True,
            vision_patch_backend="verified-equivalent-gemv",
        ),
        floating_patch_checks=patch_checks,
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
    parser.add_argument("--model", default="artifacts/models/Qwen3-VL-2B-Instruct")
    parser.add_argument("--output", type=Path, default=Path("artifacts/awq/qwen3-vl-2b"))
    args = parser.parse_args()
    calibrate(args.model, args.output)


if __name__ == "__main__":
    main()
