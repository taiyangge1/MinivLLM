"""Validate a new local model with FP16, symmetric AWQ and asymmetric AWQ.

Reuse the fixed AWQ recipe/workloads; never tune calibration on evaluation scores.
Raw subprocess logs/results stay in work-dir; output is one complete experiment.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from myvllm.layers.awq import FORMAT, sha256
from myvllm.layers.awq_asymmetric_reference import FORMAT as ASYMMETRIC_FORMAT
from myvllm.utils.experiment import (
    ROOT,
    experiment_report,
    model_identity,
    save_report,
    source_fingerprint,
)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--model", required=True, type=Path)
    p.add_argument("--revision", required=True, help="Pinned original download commit")
    p.add_argument("--name", required=True)
    p.add_argument("--work-dir", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    p.add_argument("--config", type=Path, default=ROOT / "benchmarks/awq_config.json")
    p.add_argument("--reuse-calibration", action="store_true")
    p.add_argument("--calibration-source", help="Explicit frozen artifact generator SHA")
    args = p.parse_args()
    model = str(args.model.resolve())
    identity = model_identity(model)
    if identity["revision"] != args.revision:
        raise ValueError("Original download revision differs from requested pin")
    base = json.loads(args.config.read_text())
    source = source_fingerprint()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    artifacts = {
        v: ROOT / "artifacts/awq" / (args.name + suffix)
        for v, suffix in [("symmetric", ""), ("asymmetric", "-asymmetric")]
    }
    base["models"] = [dict(name=args.name, path=model, revision=args.revision)]
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    state = dict(
        complete=False,
        protocol="awq-model-scale-validation-v1",
        model=identity,
        policy=base,
        base_config_sha256=sha256(args.config),
        calibration={},
        validation={},
        results=[],
        source_sha256=source,
        scope="FP16 activations/KV, unchanged calibration recipe, no model-specific kernel tuning",
    )

    def publish():
        if source != source_fingerprint():
            raise RuntimeError("Source changed while experiment was running")
        save_report(args.output, experiment_report(state, model=model))

    def run(label, command, extra=None):
        print("START", label, flush=True)
        log = args.work_dir / (label + ".log")
        with log.open("w") as f:
            result = subprocess.run(
                command, cwd=ROOT, env=env | (extra or {}), stdout=f, stderr=subprocess.STDOUT
            )
        if result.returncode:
            state["failure"] = dict(label=label, returncode=result.returncode, log=log.read_text())
            publish()
            raise RuntimeError(f"{label} failed; see {log}")
        if source != source_fingerprint():
            raise RuntimeError("Source changed while subprocess was running")
        print("DONE", label, flush=True)
        return log.read_text()

    publish()
    for variant, artifact in artifacts.items():
        if not args.reuse_calibration:
            command = [
                sys.executable,
                "scripts/calibrate_awq.py",
                "--model",
                model,
                "--output",
                str(artifact),
            ]
            if variant == "asymmetric":
                command += ["--asymmetric"]
            run(variant + "-calibration", command)
        manifest = json.loads((artifact / "calibration.json").read_text())
        expected = ASYMMETRIC_FORMAT if variant == "asymmetric" else FORMAT
        if manifest["format"] != expected or manifest["artifact_sha256"] != sha256(
            artifact / "weights.safetensors"
        ):
            raise ValueError("Quantized format/artifact identity mismatch")
        for key in ["weight_manifest_sha256", "metadata_sha256", "revision"]:
            if manifest["model"][key] != identity[key]:
                raise ValueError(f"Calibration model differs: {key}")
        if manifest["metadata"]["source_sha256"] != (args.calibration_source or source):
            raise ValueError("Calibration generator source mismatch")
        if manifest["calibration_sha256"] != sha256(ROOT / "benchmarks/data/calibration.jsonl"):
            raise ValueError("Calibration dataset differs")
        if manifest["zero_point"] != (variant == "asymmetric") or not all(
            layer["reconstruction_bitwise_equal"] for layer in manifest["layers"]
        ):
            raise ValueError("Quantizer/export reconstruction checks incomplete")
        state["calibration"][variant] = manifest
        publish()
    symmetric = state["calibration"]["symmetric"]
    asymmetric = state["calibration"]["asymmetric"]
    if symmetric["calibration_samples"] != asymmetric["calibration_samples"]:
        raise ValueError("Calibration token histories differ across variants")
    for pattern in ["test_awq_asymmetric_gpu.py", "test_awq_gpu.py", "test_rtn_gpu.py"]:
        state["validation"][pattern] = run(
            pattern,
            [sys.executable, "-m", "unittest", "discover", "-s", "tests", "-p", pattern, "-v"],
        )
    for variant, artifact in artifacts.items():
        label = variant + "-integration"
        state["validation"][label] = run(
            label,
            [
                sys.executable,
                "-m",
                "unittest",
                "discover",
                "-s",
                "tests",
                "-p",
                "test_awq_engine_gpu.py",
                "-v",
            ],
            {"MINIVLLM_TEST_MODEL": model, "MINIVLLM_AWQ_CHECKPOINT": str(artifact)},
        )
        publish()
    configs = {}
    for variant in ["float", "symmetric", "asymmetric"]:
        config = copy.deepcopy(base)
        config["models"] = [dict(name=args.name, path=model, revision=args.revision)]
        for phase in ["quality", "performance"]:
            config[phase]["engine_config"]["weight_quantization"] = (
                None if variant == "float" else "awq"
            )
            config[phase]["engine_config"]["awq_checkpoint"] = (
                None if variant == "float" else str(artifacts[variant])
            )
        path = args.work_dir / (variant + "-config.json")
        path.write_text(json.dumps(config, indent=2))
        configs[variant] = path
    # Compare each workload in one round; startup/calibration/compile excluded by worker.
    for case in base["performance"]["cases"]:
        for variant, config in configs.items():
            label = variant + "-" + case["name"]
            output = args.work_dir / (label + ".json")
            run(
                label,
                [
                    sys.executable,
                    "benchmarks/benchmark_baseline.py",
                    "--model",
                    model,
                    "--dtype",
                    "float16",
                    "--config",
                    str(config),
                    "--case",
                    case["name"],
                    "--output",
                    str(output),
                ],
            )
            report = json.loads(output.read_text())
            if report["metadata"]["source_sha256"] != source:
                raise ValueError("Performance worker source mismatch")
            state["results"].append(
                dict(phase="performance", case=case["name"], variant=variant, report=report)
            )
            publish()
            print("TPS", report["summary"]["tokens_per_second"], flush=True)
    for variant, config in configs.items():
        label = variant + "-quality-independent"
        output = args.work_dir / (label + ".json")
        run(
            label,
            [
                sys.executable,
                "benchmarks/evaluate_quality.py",
                "--model",
                model,
                "--dtype",
                "float16",
                "--config",
                str(config),
                "--evaluation",
                str(ROOT / "benchmarks/data/awq_independent.jsonl"),
                "--output",
                str(output),
            ],
        )
        report = json.loads(output.read_text())
        if report["metadata"]["source_sha256"] != source or report["workload"]["samples"] != 480:
            raise ValueError("Quality source/sample count mismatch")
        state["results"].append(dict(phase="quality", variant=variant, report=report))
        publish()
    state["complete"] = True
    publish()
    print("COMPLETE", args.output, flush=True)


if __name__ == "__main__":
    main()
