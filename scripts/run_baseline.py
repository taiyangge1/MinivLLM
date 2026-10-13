"""Run and aggregate only current optimized-engine regression, quality and speed.

Every CUDA workload runs in a fresh child. Strict reference alignment failures
are recorded separately from suite completeness; known failures are never turned
into numerical passes. Source/data/config/model fingerprints guard the run.
"""

import argparse
import json
import os
import subprocess
import sys
import tempfile
from pathlib import Path

from myvllm.utils.experiment import (
    ROOT,
    experiment_report,
    model_identity,
    save_report,
    source_fingerprint,
)

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def run(config_path, output, *, work_dir, model_overrides=None):
    from scripts.prepare_eval_data import verify
    from scripts.validate_gpu import require_gpu

    config = json.loads(config_path.read_text())
    models = config["models"]
    for model in models:
        model["path"] = (model_overrides or {}).get(model["name"], model["path"])
    require_gpu([model["path"] for model in models])
    verify(ROOT / "benchmarks/data")
    fingerprint = source_fingerprint()
    for model in models:
        identity = model_identity(model["path"])
        for key in ("revision", "weight_manifest_sha256", "metadata_sha256"):
            if identity[key] != model[key]:
                raise ValueError(f"Pinned model {model['name']} differs: {key}")
    work_dir.mkdir(parents=True, exist_ok=True)
    report = experiment_report(
        {
            "baseline_id": config["baseline_id"],
            "tag": config["tag"],
            "config": config,
            "complete": False,
            "run_valid": False,
            "strict_reference_passed": None,
            "regression_and_reference": None,
            "quality": [],
            "performance": [],
            "failures": [],
        },
        workload={"collection": "minivllm-small-v1"},
        measurement={
            "process_isolation": "each regression group/model/dtype/performance case",
            "scope": "current optimized production arithmetic only; no eager replacement counterfactuals",
        },
    )
    report["source_commit"] = report["metadata"]["git_commit"]

    def check_source():
        if source_fingerprint() != fingerprint:
            raise RuntimeError("Sources/config/data changed while baseline was running")

    def worker(label, command, child_output, allow_reference_failure=False):
        check_source()
        child_output.unlink(missing_ok=True)
        log = work_dir / f"{label}.log"
        with log.open("w") as stream:
            result = subprocess.run(
                [sys.executable, *command, "--output", str(child_output)],
                cwd=ROOT,
                stdout=stream,
                stderr=subprocess.STDOUT,
                env={**os.environ, "HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"},
            )
        if not child_output.exists():
            raise RuntimeError(f"Worker produced no report: {label}; log={log}")
        child = json.loads(child_output.read_text())
        if child["metadata"]["source_sha256"] != fingerprint:
            raise RuntimeError(f"Worker source differs: {label}")
        if result.returncode and not allow_reference_failure:
            raise RuntimeError(f"Worker failed: {label}; log={log}")
        check_source()
        return child

    save_report(output, report)
    try:
        print("baseline: full regression and independent reference matrix", flush=True)
        validation = worker(
            "validation",
            [
                str(ROOT / "scripts/validate_gpu.py"),
                "--models",
                *[m["path"] for m in models],
                "--dtypes",
                *config["reference"]["dtypes"],
                "--suite",
                config["reference"]["suite"],
                "--max-tokens",
                str(config["reference"]["max_tokens"]),
            ],
            work_dir / "validation.json",
            allow_reference_failure=True,
        )
        if not validation["complete"] or not validation["regression"]["passed"]:
            raise RuntimeError("Regression or reference matrix was incomplete/failed structurally")
        if len(validation["results"]) != len(models) * len(config["reference"]["dtypes"]):
            raise RuntimeError("Missing reference groups")
        for group in validation["results"]:
            if group["metadata"]["source_sha256"] != fingerprint:
                raise RuntimeError("Reference group source differs")
            if not all(mode["path_exercised"] and mode["kv_released"] for mode in group["results"]):
                raise RuntimeError("Reference mode missing or KV leaked")
        by_path = {m["path"]: m["name"] for m in models}
        for group in validation["results"]:
            expected = config["reference"]["expected_passed"][by_path[group["model"]]][
                group["dtype"]
            ]
            if expected and not group["passed"]:
                raise RuntimeError("A previously passing independent-reference contract regressed")
        report["regression_and_reference"] = validation
        report["strict_reference_passed"] = validation["passed"]
        save_report(output, report)
        for model in models:
            for dtype in config["quality"]["dtypes"]:
                label = f"quality-{model['name']}-{dtype}"
                print(f"baseline: {label}", flush=True)
                child = worker(
                    label,
                    [
                        str(ROOT / "benchmarks/evaluate_quality.py"),
                        "--model",
                        model["path"],
                        "--dtype",
                        dtype,
                        "--config",
                        str(config_path),
                    ],
                    work_dir / f"{label}.json",
                )
                if (
                    child["workload"]["samples"] != 128
                    or child["sample_limit_per_dataset"] is not None
                ):
                    raise RuntimeError("Debug subset cannot be used as full quality baseline")
                report["quality"].append({"model_name": model["name"], **child})
                save_report(output, report)
        for model in models:
            for dtype in config["performance"]["dtypes"]:
                for case in config["performance"]["cases"]:
                    label = f"performance-{model['name']}-{dtype}-{case['name']}"
                    print(f"baseline: {label}", flush=True)
                    child = worker(
                        label,
                        [
                            str(ROOT / "benchmarks/benchmark_baseline.py"),
                            "--model",
                            model["path"],
                            "--dtype",
                            dtype,
                            "--case",
                            case["name"],
                            "--config",
                            str(config_path),
                        ],
                        work_dir / f"{label}.json",
                    )
                    if (
                        len(child["trials"]) != config["performance"]["repeats"]
                        or not child["cuda_graph_batches"]
                    ):
                        raise RuntimeError("Missing performance repetitions or CUDA Graph capture")
                    report["performance"].append({"model_name": model["name"], **child})
                    save_report(output, report)
        check_source()
        report.update(complete=True, run_valid=True)
        save_report(output, report)
    except Exception as exc:
        report["failures"].append(str(exc))
        save_report(output, report)
        raise
    return report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/baseline_config.json")
    parser.add_argument("--output", type=Path, default=ROOT / "benchmarks/results/baseline.json")
    parser.add_argument(
        "--work-dir", type=Path, help="Temporary logs/raw worker files outside curated results"
    )
    parser.add_argument("--qwen-model", help="Same pinned Qwen checkpoint at another local path")
    parser.add_argument(
        "--llama-model", help="Same pinned TinyLlama checkpoint at another local path"
    )
    args = parser.parse_args()
    overrides = {
        k: v for k, v in (("qwen3", args.qwen_model), ("tinyllama", args.llama_model)) if v
    }
    if args.work_dir is not None:
        run(args.config.resolve(), args.output, work_dir=args.work_dir, model_overrides=overrides)
    else:
        with tempfile.TemporaryDirectory(prefix="minivllm-baseline-") as directory:
            run(
                args.config.resolve(),
                args.output,
                work_dir=Path(directory),
                model_overrides=overrides,
            )


if __name__ == "__main__":
    main()
