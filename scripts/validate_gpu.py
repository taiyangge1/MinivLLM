"""Fail-fast CUDA prerequisite checks, full regression, then isolated reference matrix."""

import argparse
import json
import os
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path

from myvllm.utils.experiment import ROOT, experiment_report, save_report

# Direct script execution puts scripts/, rather than the repository, on sys.path.
# Regression tests also import the benchmark and validation modules.
if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def require_gpu(models):
    import torch

    if not torch.cuda.is_available():
        raise RuntimeError("CUDA is unavailable; GPU validation cannot pass by skipping tests")
    for model in models:
        path = Path(model).expanduser()
        if not (path / "config.json").is_file() or not list(path.glob("*.safetensors")):
            raise ValueError(f"Local checkpoint with config and safetensors required: {model}")
    # The controller must not keep a CUDA context alongside the FP32 child model.


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--models", nargs="+", required=True, help="Local checkpoint directories")
    parser.add_argument(
        "--dtypes",
        nargs="+",
        choices=["float32", "float16", "bfloat16"],
        default=["float32", "float16", "bfloat16"],
    )
    parser.add_argument("--suite", choices=["smoke", "extended"], default="extended")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/validation.json"))
    parser.add_argument(
        "--skip-regression",
        action="store_true",
        help="Run only the matrix; summary explicitly records regression not run",
    )
    parser.add_argument("--regression-worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--test-id", nargs="+", help=argparse.SUPPRESS)
    args = parser.parse_args()
    require_gpu(args.models)
    if args.regression_worker:
        sys.path.insert(0, str(ROOT / "tests"))
        suite = unittest.defaultTestLoader.loadTestsFromNames(args.test_id)
        result = unittest.TextTestRunner(verbosity=2).run(suite)
        save_report(
            args.output,
            {
                "tests_run": result.testsRun,
                "failures": len(result.failures),
                "errors": len(result.errors),
                "skipped": len(result.skipped),
                "passed": result.wasSuccessful() and not result.skipped,
            },
        )
        if not result.wasSuccessful() or result.skipped:
            raise SystemExit("GPU regression failed or skipped tests; inspect log")
        return
    regression = {"run": not args.skip_regression, "passed": None}
    if not args.skip_regression:
        environment = {**os.environ, "MINIVLLM_TEST_MODEL": str(Path(args.models[0]).resolve())}

        def test_cases(suite):
            for item in suite:
                if isinstance(item, unittest.TestSuite):
                    yield from test_cases(item)
                else:
                    yield item.id()

        ids = list(test_cases(unittest.defaultTestLoader.discover(str(ROOT / "tests"))))
        gpu_ids = [name for name in ids if name.split(".")[0].endswith("_gpu")]
        cpu_ids = [name for name in ids if name not in gpu_ids]
        # Compiler caches can retain GPU tensors across engines. Each GPU test gets
        # a fresh CUDA process, rather than changing production cleanup globally.
        groups = [cpu_ids, *[[name] for name in gpu_ids]]
        regression["groups"] = []
        with tempfile.TemporaryDirectory(prefix="minivllm-regression-") as directory:
            for index, names in enumerate(groups):
                output = Path(directory) / f"{index}.json"
                result = subprocess.run(
                    [
                        sys.executable,
                        __file__,
                        "--models",
                        *args.models,
                        "--regression-worker",
                        "--test-id",
                        *names,
                        "--output",
                        str(output),
                    ],
                    cwd=ROOT,
                    env=environment,
                    check=False,
                )
                stats = json.loads(output.read_text()) if output.exists() else {"passed": False}
                regression["groups"].append(
                    {"tests": names, "exit_code": result.returncode, **stats}
                )
        regression["passed"] = all(
            g["passed"] and g["exit_code"] == 0 for g in regression["groups"]
        )
        regression["tests_run"] = sum(g.get("tests_run", 0) for g in regression["groups"])
    reports, failures = [], []
    with tempfile.TemporaryDirectory(prefix="minivllm-validation-") as directory:
        for model in args.models:
            for dtype in args.dtypes:
                output = Path(directory) / "reference.json"
                output.unlink(missing_ok=True)
                result = subprocess.run(
                    [
                        sys.executable,
                        str(ROOT / "benchmarks/validate_reference.py"),
                        "--model",
                        model,
                        "--dtype",
                        dtype,
                        "--suite",
                        args.suite,
                        "--max-tokens",
                        str(args.max_tokens),
                        "--output",
                        str(output),
                    ],
                    cwd=ROOT,
                    check=False,
                )
                if output.exists():
                    reports.append(json.loads(output.read_text()))
                if result.returncode:
                    failures.append(
                        {"model": model, "dtype": dtype, "exit_code": result.returncode}
                    )
                # Write partial results after each case so failures cannot erase completed checks.
                report = experiment_report(
                    {
                        "regression": regression,
                        "results": reports,
                        "failures": failures,
                        "passed": not failures and regression["passed"] is not False,
                        "complete": len(reports) == len(args.models) * len(args.dtypes),
                    },
                    workload={
                        "models": args.models,
                        "dtypes": args.dtypes,
                        "suite": args.suite,
                        "max_tokens": args.max_tokens,
                    },
                    measurement={"kind": "correctness", "process_isolation": "model/dtype"},
                )
                save_report(args.output, report)
    if not report["passed"] or not report["complete"]:
        raise SystemExit(f"GPU validation failed; report: {args.output}")
    print(f"GPU validation passed; report: {args.output}", flush=True)


if __name__ == "__main__":
    main()
