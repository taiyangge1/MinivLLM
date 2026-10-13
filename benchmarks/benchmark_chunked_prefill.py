"""Controlled offline comparison of full and chunked prefill.

Each mode runs in a separate process, with identical token inputs, dtype,
generation lengths and KV capacity. Warm up the actual workload before timing.
The interleaved scenario injects long prompts after short requests start decoding;
it is a scheduling experiment, not an online service load test.
"""

import argparse
import json
import math
import statistics
import subprocess
import sys
import time
from pathlib import Path

from myvllm.utils.experiment import experiment_report, save_report


def percentile(values, fraction):
    ordered = sorted(values)
    if not ordered:
        return None
    position = (len(ordered) - 1) * fraction
    lower = math.floor(position)
    upper = math.ceil(position)
    return ordered[lower] + (ordered[upper] - ordered[lower]) * (position - lower)


def latency_stats(requests):
    first = [(r["tokens_at"][0] - r["arrival"]) * 1000 for r in requests]
    intervals = [
        (b - a) * 1000 for r in requests for a, b in zip(r["tokens_at"], r["tokens_at"][1:])
    ]
    tpot = [
        (r["tokens_at"][-1] - r["tokens_at"][0]) * 1000 / (len(r["tokens_at"]) - 1)
        for r in requests
    ]
    return {
        "requests": len(requests),
        "ttft_mean_ms": statistics.mean(first),
        "ttft_p95_ms": percentile(first, 0.95),
        "tpot_mean_ms": statistics.mean(tpot),
        "itl_p95_ms": percentile(intervals, 0.95),
        "itl_max_ms": max(intervals),
    }


def run_workload(engine, short_inputs, long_inputs, params, scenario, inject_after):
    import torch

    if not engine.scheduler.is_finished():
        raise RuntimeError("Previous workload has pending requests")
    requests = []

    def submit(inputs, kind):
        for tokens in inputs:
            arrival = time.perf_counter()
            sid = engine.add_prompt(tokens, params)
            seq = engine.scheduler.waiting[-1]
            if seq.seq_id != sid:
                raise RuntimeError("Request ID mismatch")
            requests.append(
                {
                    "seq": seq,
                    "kind": kind,
                    "arrival": arrival,
                    "tokens_at": [],
                    "generated_at_injection": None,
                }
            )

    torch.cuda.synchronize()
    torch.cuda.reset_peak_memory_stats()
    start = time.perf_counter()
    submit(short_inputs, "short")
    injected = scenario == "batch"
    if injected:
        submit(long_inputs, "long")
    while not engine.scheduler.is_finished() or not injected:
        if not injected and all(r["seq"].num_completion_tokens >= inject_after for r in requests):
            for request in requests:
                request["generated_at_injection"] = request["seq"].num_completion_tokens
            submit(long_inputs, "long")
            injected = True
        engine.step()
        # Sampling returns token IDs to the CPU, synchronizing this GPU step.
        # Explicit synchronization makes the observation boundary unambiguous.
        torch.cuda.synchronize()
        now = time.perf_counter()
        for request in requests:
            count = request["seq"].num_completion_tokens
            previous = len(request["tokens_at"])
            if count == previous + 1:
                request["tokens_at"].append(now)
            elif count != previous:
                raise RuntimeError("Expected at most one generated token per request per step")
    elapsed = time.perf_counter() - start
    if any(len(r["tokens_at"]) != params.max_tokens for r in requests):
        raise RuntimeError("Generation length truncated; increase model length or KV capacity")
    if engine.scheduler.block_manager.used_block_ids:
        raise RuntimeError("Workload leaked KV blocks")
    records = [
        {
            "seq_id": r["seq"].seq_id,
            "kind": r["kind"],
            "prompt_tokens": r["seq"].num_prompt_tokens,
            "completion_tokens": len(r["tokens_at"]),
            "arrival_ms": (r["arrival"] - start) * 1000,
            "token_times_ms": [(t - start) * 1000 for t in r["tokens_at"]],
            "generated_at_injection": r["generated_at_injection"],
        }
        for r in requests
    ]
    count = len(requests) * params.max_tokens
    return {
        "scenario": scenario,
        "seconds": elapsed,
        "completion_tokens": count,
        "tokens_per_second": count / elapsed,
        "peak_allocated_mib": torch.cuda.max_memory_allocated() / 2**20,
        "all": latency_stats(requests),
        "short": latency_stats([r for r in requests if r["kind"] == "short"]),
        "long": latency_stats([r for r in requests if r["kind"] == "long"]),
        "requests": records,
    }


def worker(args):
    import torch

    from myvllm import LLM, SamplingParams

    model_length = max(args.short_len, args.long_len) + args.max_tokens
    block_size = 16
    # Reserve identical capacity sufficient for every request's complete history,
    # excluding preemption as a confounder in this scheduling comparison.
    blocks = args.num_short * math.ceil(
        (args.short_len + args.max_tokens) / block_size
    ) + args.num_long * math.ceil((args.long_len + args.max_tokens) / block_size)
    chunked = args.worker_budget != 0
    budget = args.worker_budget if chunked else max(4096, model_length)
    with LLM(
        {
            "model_name_or_path": args.model,
            "dtype": args.dtype,
            "max_model_length": model_length,
            "max_num_batched_tokens": budget,
            "max_num_sequences": args.num_short + args.num_long,
            "block_size": block_size,
            "max_cached_blocks": blocks,
            "gpu_memory_utilization": args.gpu_memory_utilization,
            "enable_chunked_prefill": chunked,
            "enforce_eager": True,
        }
    ) as engine:
        if engine.config["max_cached_blocks"] != blocks:
            raise RuntimeError("Insufficient memory for fixed KV capacity; reduce workload size")
        # Exact-length synthetic inputs measure compute/scheduling, not answer quality.
        pattern = engine.tokenizer.encode(
            "The quick brown fox jumps over the lazy dog. ", add_special_tokens=False
        )

        def tokens(length):
            return (pattern * math.ceil(length / len(pattern)))[:length]

        short_inputs = [tokens(args.short_len) for _ in range(args.num_short)]
        long_inputs = [tokens(args.long_len) for _ in range(args.num_long)]
        params = SamplingParams(max_tokens=args.max_tokens, ignore_eos=True)
        scenarios = ["batch", "interleaved"] if args.scenario == "all" else [args.scenario]
        results = []
        for scenario in scenarios:
            for _ in range(args.warmup):
                torch.manual_seed(args.seed)
                run_workload(engine, short_inputs, long_inputs, params, scenario, args.inject_after)
            for trial in range(args.repeats):
                torch.manual_seed(args.seed + trial)
                result = run_workload(
                    engine, short_inputs, long_inputs, params, scenario, args.inject_after
                )
                result["trial"] = trial
                results.append(result)
        return experiment_report(
            {
                "mode": f"chunked-{budget}" if chunked else "full",
                "token_budget": budget,
                "kv_blocks": blocks,
                "block_size": block_size,
                "gpu": torch.cuda.get_device_name(),
                "torch": torch.__version__,
                "results": results,
            },
            model=args.model,
            engine_config=dict(engine.config),
            workload={
                "short_len": args.short_len,
                "long_len": args.long_len,
                "num_short": args.num_short,
                "num_long": args.num_long,
                "max_tokens": args.max_tokens,
                "seed": args.seed,
                "scenarios": scenarios,
            },
            measurement={
                "warmup_runs": args.warmup,
                "repeats": args.repeats,
                "includes_initialization": False,
                "includes_prefill": True,
                "includes_http": False,
            },
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--budgets", type=int, nargs="+", default=[64, 128, 256])
    parser.add_argument("--short-len", type=int, default=128)
    parser.add_argument("--long-len", type=int, default=1024)
    parser.add_argument("--num-short", type=int, default=2)
    parser.add_argument("--num-long", type=int, default=2)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--inject-after", type=int, default=4)
    parser.add_argument("--warmup", type=int, default=1)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--dtype", choices=["float16", "bfloat16", "float32"], default="bfloat16")
    parser.add_argument("--gpu-memory-utilization", type=float, default=0.7)
    parser.add_argument("--scenario", choices=["batch", "interleaved", "all"], default="all")
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/chunked_prefill.json")
    )
    parser.add_argument("--worker-budget", type=int, help=argparse.SUPPRESS)
    args = parser.parse_args()
    if (
        any(
            value < 1
            for value in [
                args.short_len,
                args.long_len,
                args.num_short,
                args.num_long,
                args.repeats,
                *args.budgets,
            ]
        )
        or args.warmup < 1
    ):
        parser.error("lengths, counts, budgets, repeats and warmup must be positive")
    if not 1 <= args.inject_after < args.max_tokens:
        parser.error("inject-after must be positive and below max-tokens")
    if args.worker_budget is not None:
        print(json.dumps(worker(args)))
        return
    modes = []
    for budget in [0, *dict.fromkeys(args.budgets)]:
        name = "full" if budget == 0 else f"chunked-{budget}"
        print(f"Running {name} (warmup={args.warmup}, repeats={args.repeats})...", flush=True)
        process = subprocess.run(
            [sys.executable, __file__, *sys.argv[1:], "--worker-budget", str(budget)],
            check=True,
            stdout=subprocess.PIPE,
            text=True,
        )
        modes.append(json.loads(process.stdout))
    report = {
        "settings": {
            k: str(v) if isinstance(v, Path) else v
            for k, v in vars(args).items()
            if k != "worker_budget"
        },
        "modes": modes,
    }
    report = experiment_report(
        report,
        model=args.model,
        workload=report["settings"],
        measurement={
            "process_isolation": "prefill mode",
            "repeats": args.repeats,
            "includes_initialization": False,
            "includes_prefill": True,
        },
    )
    save_report(args.output, report)
    print("\nAcross-trial medians; latency in ms, output throughput in token/s")
    print(
        f"{'scenario':<12} {'mode':<14} {'TPS':>9} {'short TTFT':>11} "
        f"{'short TPOT':>11} {'short ITL95':>12} {'short maxITL':>13} {'long TTFT':>11}"
    )
    for mode in modes:
        for scenario in ["batch", "interleaved"]:
            rows = [r for r in mode["results"] if r["scenario"] == scenario]
            if not rows:
                continue

            def median(group, key):
                return statistics.median(r[group][key] for r in rows)

            tps = statistics.median(r["tokens_per_second"] for r in rows)
            print(
                f"{scenario:<12} {mode['mode']:<14} {tps:>9.1f} "
                f"{median('short', 'ttft_mean_ms'):>11.2f} "
                f"{median('short', 'tpot_mean_ms'):>11.2f} "
                f"{median('short', 'itl_p95_ms'):>12.2f} "
                f"{median('short', 'itl_max_ms'):>13.2f} "
                f"{median('long', 'ttft_mean_ms'):>11.2f}"
            )
    print(f"\nFull per-request timings: {args.output.resolve()}")


if __name__ == "__main__":
    main()
