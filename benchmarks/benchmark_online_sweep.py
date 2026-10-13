"""Repeat open-loop loads across rates, prefill policies and eager/Graph execution.

Each trial owns a fresh process/engine. Matched trials use identical prompt and
arrival seeds. Aggregate medians/ranges summarize trial statistics, not pooled
percentiles. Capacity is reported only at tested rates meeting every trial's SLO.
"""

import argparse
import csv
import json
import math
import statistics
import subprocess
import sys
from pathlib import Path

from myvllm.utils.experiment import experiment_report, save_report


def aggregate_trials(trials, required_slo_fraction=0.95, max_submission_lag_ms=10):
    groups = {}
    for trial in trials:
        key = (trial["mode"], trial["execution"], trial["rate"])
        groups.setdefault(key, []).append(trial)
    points = []
    for (mode, execution, rate), rows in sorted(groups.items()):
        metrics = {
            "tokens_per_second": lambda s: s["completed_tokens_per_second"],
            "short_ttft_p95_ms": lambda s: s["by_kind"]["short"]["ttft_ms"]["p95"],
            "long_ttft_p95_ms": lambda s: s["by_kind"]["long"]["ttft_ms"]["p95"],
            "itl_p95_ms": lambda s: s["completed_itl_ms"]["p95"],
            "goodput_requests_per_second": lambda s: s["all"]["goodput_requests_per_second"],
            "slo_met_fraction": lambda s: s["all"]["slo_met_fraction_of_offered"],
            "submission_lag_p95_ms": lambda s: s["submission_lag_ms"]["p95"],
        }
        values = {}
        for name, get in metrics.items():
            samples = [get(r["summary"]) for r in rows]
            samples = [v for v in samples if v is not None]
            values[name] = {
                "median": statistics.median(samples) if samples else None,
                "min": min(samples) if samples else None,
                "max": max(samples) if samples else None,
                "count": len(samples),
            }
        eligible = all(
            r["summary"]["all"]["slo_met_fraction_of_offered"] is not None
            and r["summary"]["all"]["slo_met_fraction_of_offered"] >= required_slo_fraction
            and r["summary"]["submission_lag_ms"]["p95"] <= max_submission_lag_ms
            and not r["summary"]["outcomes"].get("failed", 0)
            for r in rows
        )
        points.append(
            {
                "mode": mode,
                "execution": execution,
                "rate": rate,
                "repeats": len(rows),
                "meets_targets_in_all_trials": eligible,
                **values,
            }
        )
    capacity = []
    for mode, execution in sorted({(p["mode"], p["execution"]) for p in points}):
        tested = [p for p in points if p["mode"] == mode and p["execution"] == execution]
        qualifying = [p["rate"] for p in tested if p["meets_targets_in_all_trials"]]
        capacity.append(
            {
                "mode": mode,
                "execution": execution,
                "highest_tested_qualifying_rate": max(qualifying) if qualifying else None,
                "tested_rates": [p["rate"] for p in tested],
            }
        )
    return {
        "points": points,
        "tested_capacity": capacity,
        "required_slo_fraction": required_slo_fraction,
        "max_submission_lag_p95_ms": max_submission_lag_ms,
        "aggregation": "median/min/max of per-trial metrics; p95 values are not pooled",
    }


def write_report(output, report):
    save_report(output, report)
    points = report["aggregate"]["points"]
    fields = [
        "mode",
        "execution",
        "rate",
        "repeats",
        "meets_targets_in_all_trials",
        "tokens_per_second",
        "short_ttft_p95_ms",
        "long_ttft_p95_ms",
        "itl_p95_ms",
        "goodput_requests_per_second",
        "slo_met_fraction",
        "submission_lag_p95_ms",
    ]
    with output.with_suffix(".csv").open("w", newline="") as file:
        writer = csv.DictWriter(file, fieldnames=fields)
        writer.writeheader()
        for point in points:
            writer.writerow(
                {
                    key: point[key]["median"] if isinstance(point[key], dict) else point[key]
                    for key in fields
                }
            )
    lines = [
        "# 在线到达负载曲线",
        "",
        "每个点为多轮结果的中位数；延迟列为各轮 p95 的中位数，不是合并样本的 p95。",
        "计时不含模型初始化和预热，吞吐包含排空请求；进程内测量不含 HTTP。",
        "",
        "| 策略 | 执行 | 配置 req/s | 完成 token/s | 短 TTFT p95 ms | 长 TTFT p95 ms | ITL p95 ms | SLO 达标比例 | 每轮均达标 |",
        "| --- | --- | ---: | ---: | ---: | ---: | ---: | ---: | --- |",
    ]

    def value(point, key):
        v = point[key]["median"]
        return "—" if v is None else f"{v:.3f}"

    for p in points:
        cells = [p["mode"], p["execution"], str(p["rate"])]
        cells += [
            value(p, k)
            for k in (
                "tokens_per_second",
                "short_ttft_p95_ms",
                "long_ttft_p95_ms",
                "itl_p95_ms",
                "slo_met_fraction",
            )
        ]
        cells += ["是" if p["meets_targets_in_all_trials"] else "否"]
        lines.append("| " + " | ".join(cells) + " |")
    lines += [
        "",
        "达标比例以所有提交尝试为分母，拒绝、取消、失败和输出截断均不算达标。",
        "候选容量还要求每轮提交偏差 p95 不超过设定上限。最高合格点仅限实测到达率，",
        "不能外推未测负载、其他模型或稳定生产容量。JSON 保存各轮及范围，CSV 可绘制曲线。",
        "full 的 token 预算至少覆盖模型长度；其预算与 chunked 策略不同，实际值见各轮配置。",
        "fifo 与 fair 同预算；capped 为 FIFO 加同样的 chunk 上限，可隔离轮转/老化策略的作用。",
    ]
    output.with_suffix(".md").write_text("\n".join(lines) + "\n")


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--rates", type=float, nargs="+", default=[2, 8, 20])
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["full", "fifo", "capped", "fair"],
        default=["full", "fifo", "fair"],
    )
    parser.add_argument(
        "--executions", nargs="+", choices=["eager", "graph"], default=["eager", "graph"]
    )
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--arrivals", choices=["fixed", "poisson", "burst"], default="poisson")
    parser.add_argument("--short-len", type=int, default=32)
    parser.add_argument("--long-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=64)
    parser.add_argument("--max-sequences", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--kv-blocks", type=int, default=256)
    parser.add_argument("--prefill-chunk", type=int, default=32)
    parser.add_argument("--aging-steps", type=int, default=8)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--ttft-slo-ms", type=float, default=1000)
    parser.add_argument("--itl-slo-ms", type=float, default=100)
    parser.add_argument("--e2e-slo-ms", type=float, default=10000)
    parser.add_argument("--required-slo-fraction", type=float, default=0.95)
    parser.add_argument("--max-submission-lag-ms", type=float, default=10)
    parser.add_argument("--worker-timeout", type=float, default=600)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/online_sweep.json"))
    args = parser.parse_args()
    if (
        not 2 <= args.requests <= 200
        or min(
            args.short_len,
            args.long_len,
            args.token_budget,
            args.max_sequences,
            args.capacity,
            args.kv_blocks,
            args.prefill_chunk,
            args.aging_steps,
        )
        < 1
        or args.max_tokens < 3
    ):
        parser.error("requests must be 2..200, counts/lengths positive and max-tokens >=3")
    if any(
        not math.isfinite(v) or v <= 0 for v in (args.ttft_slo_ms, args.itl_slo_ms, args.e2e_slo_ms)
    ):
        parser.error("SLO thresholds must be finite and positive")
    if args.repeats < 2 or any(not math.isfinite(v) or v <= 0 for v in args.rates):
        parser.error("repeats must be >=2 and rates finite and positive")
    if not 0 < args.required_slo_fraction <= 1 or not math.isfinite(args.required_slo_fraction):
        parser.error("required-slo-fraction must be in (0, 1]")
    if not math.isfinite(args.max_submission_lag_ms) or args.max_submission_lag_ms <= 0:
        parser.error("max-submission-lag-ms must be finite and positive")
    if not math.isfinite(args.worker_timeout) or args.worker_timeout <= 0:
        parser.error("worker-timeout must be finite and positive")
    args.output.parent.mkdir(parents=True, exist_ok=True)
    directory = args.output.parent / f"{args.output.stem}_trials"
    directory.mkdir(exist_ok=True)
    trials = []
    modes = list(dict.fromkeys(args.modes))
    for repeat in range(args.repeats):
        # Reverse the policy order each round to reduce fixed ordering bias.
        for rate in sorted(set(args.rates)):
            for execution in dict.fromkeys(args.executions):
                for mode in modes if repeat % 2 == 0 else reversed(modes):
                    label = f"{mode}_{execution}_r{rate:g}_trial{repeat}"
                    path = directory / f"{label}.json"
                    command = [
                        sys.executable,
                        str(Path(__file__).with_name("benchmark_online.py")),
                        "--model",
                        args.model,
                        "--rate",
                        str(rate),
                        "--seed",
                        str(args.seed + repeat),
                        "--arrivals",
                        args.arrivals,
                        "--output",
                        str(path),
                    ]
                    for name in (
                        "requests",
                        "short_len",
                        "long_len",
                        "max_tokens",
                        "token_budget",
                        "max_sequences",
                        "capacity",
                        "kv_blocks",
                        "aging_steps",
                        "ttft_slo_ms",
                        "itl_slo_ms",
                        "e2e_slo_ms",
                    ):
                        command += ["--" + name.replace("_", "-"), str(getattr(args, name))]
                    if execution == "graph":
                        command.append("--cuda-graph")
                    if mode == "full":
                        command.append("--no-chunked")
                    elif mode in {"capped", "fair"}:
                        command += ["--prefill-chunk", str(args.prefill_chunk)]
                        if mode == "fair":
                            command += ["--prefill-scheduler", "fair"]
                    print(f"Running {label}...", flush=True)
                    with path.with_suffix(".log").open("w") as log:
                        process = subprocess.run(
                            command,
                            stdout=log,
                            stderr=subprocess.STDOUT,
                            timeout=args.worker_timeout,
                        )
                    if process.returncode:
                        raise RuntimeError(f"Trial failed; inspect {path.with_suffix('.log')}")
                    result = json.loads(path.read_text())
                    trials.append(
                        {
                            "mode": mode,
                            "execution": execution,
                            "rate": rate,
                            "repeat": repeat,
                            "seed": args.seed + repeat,
                            "result_file": str(path),
                            **result,
                        }
                    )
                    report = {
                        "arguments": {
                            k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()
                        },
                        "trials": trials,
                        "aggregate": aggregate_trials(
                            trials, args.required_slo_fraction, args.max_submission_lag_ms
                        ),
                    }
                    report = experiment_report(
                        report,
                        model=args.model,
                        workload=report["arguments"],
                        measurement={
                            "process_isolation": "trial",
                            "repeats": args.repeats,
                            "includes_initialization": False,
                            "includes_drain": True,
                            "includes_http": False,
                            "aggregation": "median of trial statistics",
                        },
                    )
                    write_report(args.output, report)
                    s = result["summary"]
                    print(
                        f"  tokens/s={s['completed_tokens_per_second']:.2f}, SLO={s['all']['slo_met_fraction_of_offered']:.3f}",
                        flush=True,
                    )
    print(f"Saved {args.output}, CSV and Markdown", flush=True)


if __name__ == "__main__":
    main()
