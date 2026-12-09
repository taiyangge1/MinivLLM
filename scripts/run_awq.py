"""Pinned AWQ/RTN/FP16 comparison; preserve one consolidated report."""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from myvllm.layers.awq import FORMAT, sha256
from myvllm.utils.experiment import (
    ROOT,
    experiment_report,
    model_identity,
    save_report,
    source_fingerprint,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/awq_config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=["qwen3", "tinyllama"], default=["qwen3", "tinyllama"]
    )
    parser.add_argument(
        "--phase", choices=["calibration", "quality", "performance", "all"], default="all"
    )
    parser.add_argument("--reuse-calibration", action="store_true")
    parser.add_argument(
        "--calibration-source",
        help="Explicit source SHA of a frozen calibration artifact; runtime source remains independently checked",
    )
    args = parser.parse_args()
    base = json.loads(args.config.read_text())
    source = source_fingerprint()
    args.work_dir.mkdir(parents=True, exist_ok=True)
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    results, calibration = [], []
    artifacts = {}
    for model in base["models"]:
        if model["name"] not in args.models:
            continue
        identity = model_identity(model["path"])
        for key in ("revision", "weight_manifest_sha256", "metadata_sha256"):
            if identity[key] != model[key]:
                raise ValueError(f"Pinned original model mismatch: {model['name']}/{key}")
        artifact = ROOT / model["awq_checkpoint"]
        if args.phase in ("calibration", "all") and not args.reuse_calibration:
            subprocess.run(
                [
                    sys.executable,
                    "scripts/calibrate_awq.py",
                    "--model",
                    model["path"],
                    "--output",
                    str(artifact),
                ],
                cwd=ROOT,
                env=env,
                check=True,
            )
        manifest = json.loads((artifact / "calibration.json").read_text())
        if (
            manifest["metadata"]["source_sha256"] != (args.calibration_source or source)
            or manifest["format"] != FORMAT
        ):
            raise ValueError("Calibration is not from the current source; regenerate it")
        if manifest["artifact_sha256"] != sha256(artifact / "weights.safetensors"):
            raise ValueError("Calibrated weight artifact changed")
        if manifest["calibration_sha256"] != sha256(ROOT / "benchmarks/data/calibration.jsonl"):
            raise ValueError("Calibration dataset differs")
        calibration.append(dict(model=model["name"], manifest=manifest))
        artifacts[model["name"]] = manifest["artifact_sha256"]

    def publish(complete=False):
        if source_fingerprint() != source:
            raise RuntimeError("Executable/config/data changed during AWQ experiment")
        save_report(
            args.output,
            experiment_report(
                dict(
                    complete=complete,
                    protocol="awq-symmetric-w4a16-v1",
                    phase=args.phase,
                    policy=base,
                    calibration=calibration,
                    results=results,
                ),
                measurement=dict(
                    paired=True,
                    process_isolation="model/variant/phase/case",
                    variants=["float", "rtn4", "awq4"],
                    weight_bits=4,
                    group_size=128,
                    encoding="symmetric shared signed-nibble W4A16",
                    kv_quantization=False,
                    calibration_in_timed_region=False,
                    calibration_source_sha256=args.calibration_source or source,
                    quality_loss_is_not_kernel_tolerance=True,
                ),
            ),
        )

    publish()
    for model in base["models"]:
        if model["name"] not in args.models:
            continue
        jobs = []
        if args.phase in ("quality", "all"):
            jobs += [("quality", None, v) for v in ("float", "rtn4", "awq4")]
        if args.phase in ("performance", "all"):
            jobs += [
                ("performance", case, v)
                for case in base["performance"]["cases"]
                for v in ("float", "rtn4", "awq4")
            ]
        for phase, case, variant in jobs:
            config = copy.deepcopy(base)
            for key in ("quality", "performance"):
                config[key]["engine_config"]["weight_quantization"] = {
                    "float": None,
                    "rtn4": "rtn",
                    "awq4": "awq",
                }[variant]
                config[key]["engine_config"]["awq_checkpoint"] = (
                    str(ROOT / model["awq_checkpoint"]) if variant == "awq4" else None
                )
            label = f"{model['name']}-{variant}-{phase}" + (f"-{case['name']}" if case else "")
            path = args.work_dir / (label + ".json")
            config_path = args.work_dir / (label + "-config.json")
            config_path.write_text(json.dumps(config))
            command = [
                sys.executable,
                "benchmarks/evaluate_quality.py"
                if phase == "quality"
                else "benchmarks/benchmark_baseline.py",
                "--model",
                model["path"],
                "--dtype",
                "float16",
                "--config",
                str(config_path),
                "--output",
                str(path),
            ]
            if case:
                command += ["--case", case["name"]]
            print(label, flush=True)
            subprocess.run(command, cwd=ROOT, env=env, check=True)
            report = json.loads(path.read_text())
            if report["metadata"]["source_sha256"] != source:
                raise RuntimeError("Worker source mismatch")
            if (
                variant == "awq4"
                and sha256(ROOT / model["awq_checkpoint"] / "weights.safetensors")
                != artifacts[model["name"]]
            ):
                raise RuntimeError("AWQ artifact changed during experiment")
            results.append(dict(model=model["name"], variant=variant, phase=phase, report=report))
            publish()
    publish(complete=True)


if __name__ == "__main__":
    main()
