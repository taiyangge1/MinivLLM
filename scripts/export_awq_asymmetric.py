"""Replay frozen local AWQ calibration and export a deployable asymmetric format.

Reject any projection/input-scale difference against the frozen dense candidate.
Preserve its upstream FP16 quantizer arithmetic; no evaluation-based tuning.
"""

import argparse
import json
import sys
import time
from pathlib import Path

import torch
from safetensors import safe_open
from safetensors.torch import save_file
from transformers import AutoModelForCausalLM, AutoTokenizer

from myvllm.layers.awq import sha256
from myvllm.layers.awq_asymmetric_reference import FORMAT, dequantize_weight, quantize_weight
from myvllm.utils.experiment import ROOT, collect_metadata, model_identity, source_fingerprint

sys.path.insert(0, str(ROOT))
from benchmarks.validate_awq_candidates import calibrate_local


@torch.inference_mode()
def export(name, output):
    start = time.perf_counter()
    source = source_fingerprint()
    spec = next(
        m
        for m in json.loads((ROOT / "benchmarks/awq_config.json").read_text())["models"]
        if m["name"] == name
    )
    identity = model_identity(spec["path"])
    for key in ["weight_manifest_sha256", "metadata_sha256"]:
        assert identity[key] == spec[key]
    frozen_dir = ROOT / f"artifacts/awq/quality-validation/{name}-local_asym"
    frozen = json.loads((frozen_dir / "candidate.json").read_text())
    assert sha256(frozen_dir / "dense.safetensors") == frozen["weights_sha256"]
    assert frozen["calibration"]["calibration_sha256"] == sha256(
        ROOT / "benchmarks/data/calibration.jsonl"
    )
    for key in ["weight_manifest_sha256", "metadata_sha256"]:
        assert frozen["model"][key] == identity[key]
    torch.manual_seed(939)
    torch.backends.cuda.matmul.allow_tf32 = False
    model = (
        AutoModelForCausalLM.from_pretrained(
            spec["path"], dtype=torch.float16, attn_implementation="eager", local_files_only=True
        )
        .eval()
        .cuda()
    )
    model.config.use_cache = False
    tokenizer = AutoTokenizer.from_pretrained(spec["path"], local_files_only=True)
    tensors = {}
    checks = []
    with safe_open(str(frozen_dir / "dense.safetensors"), framework="pt", device="cpu") as saved:

        def observe(key, weight, inverse, dense):
            packed, scales, zeros = quantize_weight(weight, 128)
            rebuilt = dequantize_weight(packed, scales, zeros, weight.shape[1], 128)
            assert torch.equal(rebuilt, dense), f"Quantizer arithmetic mismatch: {key}"
            if key.endswith("qkv_projection"):
                names = [key.replace("qkv_projection", n) for n in ["q_proj", "k_proj", "v_proj"]]
            elif key.endswith("gate_up"):
                names = [key.replace("gate_up", n) for n in ["gate_proj", "up_proj"]]
            else:
                names = [key]
            frozen_dense = torch.cat([saved.get_tensor(n + ".weight") for n in names]).cuda()
            assert torch.equal(rebuilt, frozen_dense), f"Frozen weight changed: {key}"
            for n in names:
                assert torch.equal(inverse, saved.get_tensor(n + ".awq_input_inverse").cuda()), (
                    f"Frozen inverse changed: {n}"
                )
            for suffix, value in [
                ("qweight", packed),
                ("weight_scales", scales),
                ("weight_zero_points", zeros),
                ("input_scales", inverse),
            ]:
                tensors[key + "." + suffix] = value.cpu()
            checks.append(
                dict(
                    name=key,
                    shape=list(weight.shape),
                    reconstruction_bitwise_equal=True,
                    input_inverse_bitwise_equal=True,
                )
            )

        calibration = calibrate_local(
            model, tokenizer, ROOT / spec["awq_checkpoint"], True, observe
        )
    assert len(checks) == len(model.model.layers) * 4
    assert calibration == frozen["calibration"], "Calibration recipe/results changed"
    output.mkdir(parents=True, exist_ok=True)
    save_file(tensors, str(output / "weights.safetensors"), metadata={"format": FORMAT})
    assert source == source_fingerprint()
    manifest = dict(
        format=FORMAT,
        group_size=128,
        bits=4,
        zero_point=True,
        model=identity,
        metadata=collect_metadata(spec["path"]),
        artifact_sha256=sha256(output / "weights.safetensors"),
        calibration_sha256=calibration["calibration_sha256"],
        calibration=calibration,
        frozen_candidate_sha256=frozen["weights_sha256"],
        frozen_candidate_manifest_sha256=sha256(frozen_dir / "candidate.json"),
        calibration_source_sha256=frozen["source_sha256"],
        projection_checks=checks,
        encoding="U4 input-channel nibbles; U4 group-zero nibbles; even index low; FP16 scales; partial groups zero padded",
        elapsed_seconds=time.perf_counter() - start,
    )
    (output / "calibration.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2, allow_nan=False) + "\n"
    )
    print("Exported frozen candidate exactly:", name, len(checks), output, flush=True)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, choices=["qwen3", "tinyllama"])
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    export(args.model, args.output)


if __name__ == "__main__":
    main()
