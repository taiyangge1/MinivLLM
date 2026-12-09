"""Pinned RTN W4A16 quality and performance against the same-source FP16 engine.

No evaluation sample limit; each worker is isolated. Only the consolidated report
is published, raw worker reports remain in an optional /tmp work directory.
"""

import argparse
import copy
import json
import os
import subprocess
import sys
from pathlib import Path

from myvllm.utils.experiment import (
    ROOT,
    experiment_report,
    model_identity,
    save_report,
    source_fingerprint,
)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/rtn_config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=["qwen3", "tinyllama"], default=["qwen3", "tinyllama"]
    )
    parser.add_argument("--phase", choices=["quality", "performance", "all"], default="all")
    args = parser.parse_args()
    base = json.loads(args.config.read_text())
    source = source_fingerprint()
    for model in base["models"]:
        if model["name"] not in args.models:
            continue
        identity = model_identity(model["path"])
        for key in ("revision", "weight_manifest_sha256", "metadata_sha256"):
            if model[key] != identity[key]:
                raise ValueError(f"Pinned model differs: {model['name']}/{key}")
    args.work_dir.mkdir(parents=True, exist_ok=True)
    results = []
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    for model in base["models"]:
        if model["name"] not in args.models:
            continue
        jobs = []
        if args.phase in ("quality", "all"):
            jobs += [("quality", None, variant) for variant in ("float", "rtn4")]
        if args.phase in ("performance", "all"):
            jobs += [
                ("performance", case, variant)
                for case in base["performance"]["cases"]
                for variant in ("float", "rtn4")
            ]
        for phase, case, variant in jobs:
            config = copy.deepcopy(base)
            for name in ("quality", "performance"):
                config[name]["engine_config"]["weight_quantization"] = (
                    "rtn" if variant == "rtn4" else None
                )
            label = f"{model['name']}-{variant}-{phase}" + (f"-{case['name']}" if case else "")
            config_path = args.work_dir / (label + "-config.json")
            config_path.write_text(json.dumps(config))
            path = args.work_dir / (label + ".json")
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
            if source_fingerprint() != source or report["metadata"]["source_sha256"] != source:
                raise RuntimeError("Executable/config/data source changed during evaluation")
            results.append(dict(model=model["name"], variant=variant, phase=phase, report=report))
            save_report(
                args.output,
                experiment_report(
                    dict(
                        complete=False,
                        protocol="rtn-w4a16-v1",
                        phase=args.phase,
                        policy=base,
                        results=results,
                    ),
                    measurement=dict(
                        paired=True,
                        process_isolation="model/variant/phase/case",
                        calibration=False,
                        kv_quantization=False,
                        quality_loss_is_not_kernel_tolerance=True,
                    ),
                ),
            )
    report = json.loads(args.output.read_text())
    report["complete"] = True
    save_report(args.output, report)


if __name__ == "__main__":
    main()
