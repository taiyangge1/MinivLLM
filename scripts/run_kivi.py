"""Isolated, paired floating/KIVI evaluation; never overwrites optimized-v1.

Every variant uses the same workload, page size, chunking and memory capacity.
A quality sample limit is not exposed: published quality covers all 128 samples.
"""

import argparse
import copy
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


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/kivi_config.json")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--models", nargs="+", choices=["qwen3", "tinyllama"], default=["qwen3", "tinyllama"]
    )
    parser.add_argument("--phase", choices=["quality", "performance", "all"], default="all")
    args = parser.parse_args()
    base = json.loads(args.config.read_text())
    for model in base["models"]:
        if model["name"] in args.models:
            identity = model_identity(model["path"])
            for key in ("revision", "weight_manifest_sha256", "metadata_sha256"):
                if identity[key] != model[key]:
                    raise ValueError(f"Pinned model differs: {model['name']}/{key}")
    source = source_fingerprint()
    env = os.environ | {"HF_HUB_OFFLINE": "1", "TRANSFORMERS_OFFLINE": "1"}
    results = []
    with tempfile.TemporaryDirectory(prefix="minivllm-kivi-") as directory:
        temp = Path(directory)
        for model in base["models"]:
            if model["name"] not in args.models:
                continue
            for variant, bits in [("float", None), ("legacy4", 4), ("kivi4", 4), ("kivi2", 2)]:
                config = copy.deepcopy(base)
                for phase in ("quality", "performance"):
                    config[phase]["engine_config"]["kv_cache_quantization"] = (
                        "kivi" if bits else None
                    )
                    if bits:
                        config[phase]["engine_config"]["kv_cache_bits"] = bits
                    if variant == "legacy4":
                        cfg = config[phase]["engine_config"]
                        cfg.update(
                            kv_cache_metadata_dtype="float32",
                            kv_cache_direct_write=False,
                            block_size=16,
                            kv_cache_group_size=16,
                            max_cached_blocks=cfg["max_cached_blocks"] * cfg["block_size"] // 16,
                        )
                config_path = temp / "config.json"
                config_path.write_text(json.dumps(config))
                for phase in ("quality", "performance"):
                    if args.phase not in (phase, "all"):
                        continue
                    cases = [None] if phase == "quality" else config[phase]["cases"]
                    for dtype in config[phase]["dtypes"]:
                        for case in cases:
                            name = f"{model['name']}/{variant}/{dtype}/{phase}"
                            name += "/" + case["name"] if case else ""
                            print(name, flush=True)
                            report_path = temp / "worker.json"
                            report_path.unlink(missing_ok=True)
                            script = (
                                "benchmarks/evaluate_quality.py"
                                if phase == "quality"
                                else "benchmarks/benchmark_baseline.py"
                            )
                            command = [
                                sys.executable,
                                script,
                                "--model",
                                model["path"],
                                "--dtype",
                                dtype,
                                "--config",
                                str(config_path),
                                "--output",
                                str(report_path),
                            ]
                            if case:
                                command += ["--case", case["name"]]
                            subprocess.run(command, cwd=ROOT, env=env, check=True)
                            report = json.loads(report_path.read_text())
                            if (
                                source_fingerprint() != source
                                or report["metadata"]["source_sha256"] != source
                            ):
                                raise RuntimeError("Executable source changed during evaluation")
                            results.append(
                                dict(
                                    model=model["name"], variant=variant, phase=phase, report=report
                                )
                            )
    save_report(
        args.output,
        experiment_report(
            dict(
                complete=True,
                protocol="kivi-paged-v2",
                phase=args.phase,
                policy=base,
                results=results,
            ),
            measurement=dict(
                paired=True,
                process_isolation="each model/variant/dtype/case",
                codebook_training=False,
                value_eviction="page aligned",
                quality_loss_is_not_kernel_tolerance=True,
            ),
        ),
    )


if __name__ == "__main__":
    main()
