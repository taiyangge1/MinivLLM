"""Freeze AWQ candidates before independent evaluation; dense quality only.

local_asym calls the unchanged local search functions with only their weight
reconstruction function replaced. All features, grids, clipping guards and input
rounding match the frozen local symmetric recipe. No production kernel changes.
"""

import argparse
import hashlib
import json
import sys
import time
from datetime import datetime, timezone
from pathlib import Path
from unittest.mock import patch

import torch
import torch.nn.functional as F
from safetensors import safe_open
from safetensors.torch import load_file, save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from myvllm.layers import awq
from myvllm.layers.rtn_reference import dequantize_weight
from myvllm.utils.experiment import (
    ROOT,
    experiment_report,
    model_identity,
    save_report,
    source_fingerprint,
)

sys.path.insert(0, str(ROOT))
from benchmarks.compare_awq_reference import (
    UPSTREAM,
    calibrate,
    install_local,
    official_functions,
    score,
)

VARIANTS = ("float", "local", "local_asym", "official_asym")
FORMAT = "minivllm-awq-dense-quality-only-v1"


def attach_inverse(linear, inverse):
    linear.register_buffer("awq_input_inverse", inverse)

    def hook(module, args):
        return (awq.scaled_input(args[0], module.awq_input_inverse),)

    linear.register_forward_pre_hook(hook)


@torch.inference_mode()
def calibrate_local(model, tokenizer, artifact, asymmetric, observer=None):
    # Same capture and sampling as scripts/calibrate_awq.py; no labels or eval.
    rows = [
        json.loads(line)
        for line in (ROOT / "benchmarks/data/calibration.jsonl").read_text().splitlines()
    ]
    assert len(rows) == 32 and all(r["split"] == "train" for r in rows)
    features, handles, tokens = {}, [], []
    suffixes = ("self_attn.q_proj", "self_attn.o_proj", "mlp.gate_proj", "mlp.down_proj")
    for name, module in model.named_modules():
        if name.endswith(suffixes):
            features[name] = []

            def hook(mod, args, key=name, store=features):
                x = args[0].reshape(-1, args[0].shape[-1])
                indices = torch.linspace(
                    0, x.shape[0] - 1, min(16, x.shape[0]), device=x.device
                ).long()
                store[key].append(x[indices].cpu())

            handles.append(module.register_forward_pre_hook(hook))
    try:
        for row in rows:
            ids = tokenizer.encode(row["text"], add_special_tokens=False, verbose=False)[:128]
            tokens.append(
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
    original_rebuild = awq.reconstructed
    _, asymmetric_quantizer = official_functions(False)

    def rebuild(w, group):
        return (
            asymmetric_quantizer(w, n_bit=4, zero_point=True, q_group_size=group)
            if asymmetric
            else original_rebuild(w, group)
        )

    history = []
    with safe_open(str(artifact / "weights.safetensors"), framework="pt", device="cpu") as packed:
        with patch.object(awq, "reconstructed", rebuild):
            for i, block in enumerate(model.model.layers):
                specs = [
                    (
                        "self_attn.qkv_projection",
                        "self_attn.q_proj",
                        [block.self_attn.q_proj, block.self_attn.k_proj, block.self_attn.v_proj],
                        False,
                    ),
                    ("self_attn.o_proj", "self_attn.o_proj", [block.self_attn.o_proj], True),
                    (
                        "mlp.gate_up",
                        "mlp.gate_proj",
                        [block.mlp.gate_proj, block.mlp.up_proj],
                        True,
                    ),
                    ("mlp.down_proj", "mlp.down_proj", [block.mlp.down_proj], True),
                ]
                for target, feature, linears, clip in specs:
                    key = f"model.layers.{i}.{target}"
                    x = features.pop(f"model.layers.{i}.{feature}").cuda()
                    weight = torch.cat([m.weight for m in linears]).contiguous()
                    candidate, inverse, stats = awq.search_scale(weight, x)
                    if clip:
                        indices = torch.linspace(
                            0, x.shape[0] - 1, min(64, x.shape[0]), device=x.device
                        ).long()
                        clipped, clip_stats = awq.search_clip(
                            candidate, awq.scaled_input(x[indices], inverse)
                        )
                        reference = F.linear(x, weight).float()
                        out = F.linear(awq.scaled_input(x, inverse), rebuild(clipped, 128)).float()
                        final_mse = (out - reference).square().mean().item()
                        accepted = final_mse < stats["scale_mse"]
                        if accepted:
                            candidate = clipped
                        stats["clip"] = clip_stats | dict(
                            full_rows_accepted=accepted, full_rows_mse=final_mse
                        )
                    dense = rebuild(candidate, 128)
                    assert (
                        torch.isfinite(dense).all()
                        and torch.isfinite(inverse).all()
                        and (inverse > 0).all()
                    )
                    if not asymmetric:
                        old_inv = packed.get_tensor(key + ".input_scales").cuda()
                        old_dense = dequantize_weight(
                            packed.get_tensor(key + ".qweight").cuda(),
                            packed.get_tensor(key + ".weight_scales").cuda(),
                            inverse.numel(),
                        )
                        assert torch.equal(inverse, old_inv), (
                            f"Symmetric control inverse mismatch: {key}"
                        )
                        assert torch.equal(dense, old_dense), (
                            f"Symmetric control weight mismatch: {key}"
                        )
                    if observer is not None:
                        observer(key, candidate, inverse, dense)
                    offset = 0
                    for linear in linears:
                        linear.weight.copy_(dense[offset : offset + linear.out_features])
                        offset += linear.out_features
                        attach_inverse(linear, inverse)
                    history.append(
                        dict(
                            name=key,
                            calibration_rows=len(x),
                            symmetric_matches_frozen_artifact=not asymmetric,
                            **stats,
                        )
                    )
                print(f"local calibration {i + 1}/{len(model.model.layers)}", flush=True)
    return dict(
        history=history,
        calibration_samples=tokens,
        asymmetric=asymmetric,
        policy=dict(
            sequence_length=128,
            samples_per_text=16,
            scale_grid=20,
            clip_grid=10,
            clip_tokens=64,
            merged_projections=True,
            qkv_clipping=False,
            full_linear_clip_guards=True,
            seed=939,
        ),
        calibration_sha256=awq.sha256(ROOT / "benchmarks/data/calibration.jsonl"),
    )


def save_candidate(model, path, manifest):
    path.mkdir(parents=True, exist_ok=True)
    save_file(
        {name: value.detach().cpu().contiguous() for name, value in model.state_dict().items()},
        str(path / "dense.safetensors"),
        metadata={"format": FORMAT},
    )
    manifest.update(
        format=FORMAT,
        weights_sha256=awq.sha256(path / "dense.safetensors"),
        frozen_at_utc=datetime.now(timezone.utc).isoformat(),
    )
    save_report(path / "candidate.json", manifest)


def load_candidate(model, path, spec, variant):
    manifest = json.loads((path / "candidate.json").read_text())
    assert manifest["format"] == FORMAT and manifest["variant"] == variant
    assert manifest["model"]["weight_manifest_sha256"] == spec["weight_manifest_sha256"]
    assert manifest["model"]["metadata_sha256"] == spec["metadata_sha256"]
    assert awq.sha256(path / "dense.safetensors") == manifest["weights_sha256"]
    state = load_file(str(path / "dense.safetensors"))
    for name, module in model.named_modules():
        if name + ".awq_input_inverse" in state:
            attach_inverse(module, state[name + ".awq_input_inverse"].to(module.weight.device))
    model.load_state_dict(state, strict=True)
    return manifest


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["qwen3", "tinyllama"])
    p.add_argument("--variant", required=True, choices=VARIANTS + ("verify_local_sym",))
    p.add_argument("--phase", required=True, choices=["freeze", "evaluate"])
    p.add_argument("--checkpoint", required=True, type=Path)
    p.add_argument("--evaluation", type=Path, default=ROOT / "benchmarks/data/evaluation.jsonl")
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    config = json.loads((ROOT / "benchmarks/awq_config.json").read_text())
    spec = next(m for m in config["models"] if m["name"] == args.model)
    source = source_fingerprint()
    start = time.perf_counter()
    identity = model_identity(spec["path"])
    for field in ["weight_manifest_sha256", "metadata_sha256"]:
        assert identity[field] == spec[field]
    artifact = ROOT / spec["awq_checkpoint"]
    artifact_hash = awq.sha256(artifact / "weights.safetensors")
    old = json.loads((artifact / "calibration.json").read_text())
    assert old["artifact_sha256"] == artifact_hash
    for field in ["weight_manifest_sha256", "metadata_sha256"]:
        assert old["model"][field] == identity[field]
    upstream_hashes = {f.name: awq.sha256(f) for f in UPSTREAM.iterdir() if f.is_file()}
    torch.manual_seed(939)
    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["path"], dtype=torch.float16, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .cuda()
    )
    model.config.use_cache = False
    if args.phase == "freeze":
        assert args.variant in ("local_asym", "official_asym", "verify_local_sym")
        if args.variant == "official_asym":
            calibration = calibrate(model, tokenizer, False)
        else:
            calibration = calibrate_local(model, tokenizer, artifact, args.variant == "local_asym")
        result = dict(
            variant=args.variant,
            model=identity,
            source_sha256=source,
            calibration=calibration,
            upstream_hashes=upstream_hashes,
            original_artifact_sha256=artifact_hash,
        )
        if args.variant != "verify_local_sym":
            save_candidate(model, args.checkpoint, result)
    else:
        assert args.variant in VARIANTS
        frozen = None
        if args.variant == "local":
            install_local(model, artifact)
        elif args.variant != "float":
            frozen = load_candidate(model, args.checkpoint, spec, args.variant)
        rows = [json.loads(line) for line in args.evaluation.read_text().splitlines()]
        data_hash = awq.sha256(args.evaluation)
        result = dict(
            variant=args.variant,
            evaluation_file=str(args.evaluation),
            evaluation_sha256=data_hash,
            samples=len(rows),
            candidate_manifest=frozen,
            **score(model, tokenizer, config["quality"], rows),
        )
        assert data_hash == awq.sha256(args.evaluation)
    assert source == source_fingerprint()
    assert upstream_hashes == {f.name: awq.sha256(f) for f in UPSTREAM.iterdir() if f.is_file()}
    save_report(
        args.output,
        experiment_report(
            dict(**result, elapsed_seconds=time.perf_counter() - start),
            model=spec["path"],
            workload=dict(
                policy=config["quality"],
                original_artifact_sha256=artifact_hash,
                upstream_hashes=upstream_hashes,
            ),
            measurement=dict(
                phase=args.phase,
                backend="Transformers eager FP16 dense reference",
                performance_measured=False,
                production_changed=False,
            ),
        ),
    )


if __name__ == "__main__":
    main()
