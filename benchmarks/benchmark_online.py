"""Open-loop in-process load: arrivals never wait for previous completions.

No HTTP overhead. Worker timestamps measure generation latency, independent of
consumer scheduling. Fixed/Poisson/burst arrivals use a reproducible random seed.
"""

import argparse
import json
import math
import random
import statistics
import threading
import time
from collections import Counter
from pathlib import Path

from myvllm import ContinuousBatching, RequestQueueFull, SamplingParams
from myvllm.utils.experiment import experiment_report, save_report


def arrival_offsets(count, rate, distribution, seed):
    rng = random.Random(seed)
    offsets = [0.0]
    for _ in range(1, count):
        delay = (
            0
            if distribution == "burst"
            else (rng.expovariate(rate) if distribution == "poisson" else 1 / rate)
        )
        offsets.append(offsets[-1] + delay)
    return offsets


def distribution(values):
    if not values:
        return {"count": 0, "mean": None, "p50": None, "p95": None, "p99": None}
    values = sorted(values)

    def percentile(p):
        i = (len(values) - 1) * p
        lo, hi = math.floor(i), math.ceil(i)
        return values[lo] + (values[hi] - values[lo]) * (i - lo)

    return {
        "count": len(values),
        "mean": statistics.mean(values),
        **{f"p{p}": percentile(p / 100) for p in (50, 95, 99)},
    }


def summarize(records, elapsed, *, ttft_slo_ms=1000, itl_slo_ms=100, e2e_slo_ms=10000):
    completed = [r for r in records if r["outcome"] == "completed"]
    accepted = [r for r in records if r["outcome"] != "rejected"]
    intervals = [dt for r in completed for dt in r["itl_ms"]]
    tokens = sum(r.get("generated_tokens", 0) for r in accepted)

    def metrics(rows):
        done = [r for r in rows if r["outcome"] == "completed"]
        good = [
            r
            for r in done
            if r.get("length_satisfied", True)
            and r["ttft_ms"] is not None
            and r["ttft_ms"] <= ttft_slo_ms
            and r["e2e_ms"] <= e2e_slo_ms
            and max(r["itl_ms"], default=0) <= itl_slo_ms
        ]
        return {
            "offered": len(rows),
            "completed": len(done),
            "slo_met_requests": len(good),
            "slo_met_fraction_of_offered": len(good) / len(rows) if rows else None,
            "slo_met_fraction_of_completed": len(good) / len(done) if done else None,
            "goodput_requests_per_second": len(good) / elapsed,
            "ttft_ms": distribution([r["ttft_ms"] for r in done if r["ttft_ms"] is not None]),
            "e2e_ms": distribution([r["e2e_ms"] for r in done]),
            "itl_ms": distribution([dt for r in done for dt in r["itl_ms"]]),
            "manager_queue_ms": distribution(
                [r["admission_ms"] for r in done if r.get("admission_ms") is not None]
            ),
            "engine_queue_ms": distribution(
                [r["engine_queue_ms"] for r in done if r.get("engine_queue_ms") is not None]
            ),
            "first_token_after_schedule_ms": distribution(
                [
                    r["first_token_after_schedule_ms"]
                    for r in done
                    if r.get("first_token_after_schedule_ms") is not None
                ]
            ),
        }

    return {
        "seconds": elapsed,
        "outcomes": dict(Counter(r["outcome"] for r in records)),
        "finish_reasons": dict(Counter(r.get("finish_reason") for r in accepted)),
        "attempted_requests_per_second_including_drain": len(records) / elapsed,
        "completed_requests_per_second": len(completed) / elapsed,
        "generated_tokens_per_second": tokens / elapsed,
        "completed_tokens_per_second": sum(r["generated_tokens"] for r in completed) / elapsed,
        "completed_ttft_ms": distribution(
            [r["ttft_ms"] for r in completed if r["ttft_ms"] is not None]
        ),
        "completed_e2e_ms": distribution([r["e2e_ms"] for r in completed]),
        "completed_itl_ms": distribution(intervals),
        "completed_tpot_ms": distribution(
            [r["tpot_ms"] for r in completed if r["tpot_ms"] is not None]
        ),
        "submission_lag_ms": distribution([r["submission_lag_ms"] for r in records]),
        "slo": {"ttft_ms": ttft_slo_ms, "max_itl_ms": itl_slo_ms, "e2e_ms": e2e_slo_ms},
        "all": metrics(records),
        "by_kind": {
            kind: metrics([r for r in records if r.get("kind") == kind])
            for kind in ("short", "long")
        },
    }


def run_load(
    manager,
    prompts,
    *,
    count,
    rate,
    arrivals="poisson",
    seed=42,
    max_tokens=32,
    cancel_every=0,
    timeout_every=0,
    request_timeout=0.05,
    ttft_slo_ms=1000,
    itl_slo_ms=100,
    e2e_slo_ms=10000,
):
    records = []
    threads = []
    lock = threading.Lock()
    start = time.perf_counter()
    baseline = manager.stats()

    def consume(handle, record, cancel):
        times = []
        try:
            for event in handle:
                if event.token_id is not None:
                    times.append(event.generated_at)
                    if cancel and len(times) == 2:
                        handle.cancel()
            result = handle.result()
            if len(times) != len(result.token_ids):
                raise RuntimeError("Stream and final token counts differ")
            if result.finish_reason == "max_tokens" and len(result.token_ids) != max_tokens:
                raise RuntimeError("Successful request returned an unexpected token count")
            record.update(
                outcome="completed"
                if result.finish_reason
                in {"eos", "max_tokens", "max_model_length", "stop_token", "stop_string"}
                else "cancelled",
                finish_reason=result.finish_reason,
                generated_tokens=len(result.token_ids),
                length_satisfied=len(result.token_ids) == max_tokens,
                ttft_ms=None if result.ttft_seconds is None else result.ttft_seconds * 1000,
                e2e_ms=(result.finished_at - result.submitted_at) * 1000,
                admission_ms=None
                if result.admitted_at is None
                else (result.admitted_at - result.submitted_at) * 1000,
                engine_queue_ms=None
                if result.first_scheduled_at is None or result.admitted_at is None
                else (result.first_scheduled_at - result.admitted_at) * 1000,
                first_token_after_schedule_ms=None
                if result.first_token_at is None or result.first_scheduled_at is None
                else (result.first_token_at - result.first_scheduled_at) * 1000,
                itl_ms=[(b - a) * 1000 for a, b in zip(times, times[1:])],
                tpot_ms=(times[-1] - times[0]) * 1000 / (len(times) - 1)
                if len(times) > 1
                else None,
                lifecycle={
                    "state": handle.snapshot().state.value,
                    "submitted_ms": (result.submitted_at - start) * 1000,
                    "admitted_ms": None
                    if result.admitted_at is None
                    else (result.admitted_at - start) * 1000,
                    "first_token_ms": None
                    if result.first_token_at is None
                    else (result.first_token_at - start) * 1000,
                    "first_scheduled_ms": None
                    if result.first_scheduled_at is None
                    else (result.first_scheduled_at - start) * 1000,
                    "finished_ms": (result.finished_at - start) * 1000,
                },
            )
        except Exception as exc:
            snapshot = handle.snapshot()
            record.update(
                outcome="failed",
                error=str(exc),
                finish_reason=snapshot.finish_reason,
                generated_tokens=snapshot.generated_tokens,
            )
        with lock:
            records.append(record)

    for i, offset in enumerate(arrival_offsets(count, rate, arrivals, seed)):
        remaining = start + offset - time.perf_counter()
        if remaining > 0:
            time.sleep(remaining)
        record = {
            "request_id": f"load-{i}",
            "kind": "long" if i % 2 else "short",
            "scheduled_arrival_ms": offset * 1000,
            "submission_lag_ms": max(0, time.perf_counter() - start - offset) * 1000,
        }
        try:
            handle = manager.submit(
                prompts[i % len(prompts)],
                SamplingParams(max_tokens=max_tokens, ignore_eos=True),
                request_id=record["request_id"],
                stream=True,
                request_timeout=request_timeout
                if timeout_every and (i + 1) % timeout_every == 0
                else None,
            )
        except RequestQueueFull:
            record["outcome"] = "rejected"
            records.append(record)
            continue
        except RuntimeError as exc:
            record.update(outcome="failed", error=str(exc), generated_tokens=0)
            records.append(record)
            continue
        thread = threading.Thread(
            target=consume,
            args=(handle, record, bool(cancel_every and (i + 1) % cancel_every == 0)),
        )
        thread.start()
        threads.append(thread)
    arrival_window = time.perf_counter() - start
    for thread in threads:
        thread.join()
    elapsed = time.perf_counter() - start
    stats = manager.stats()
    if stats["unfinished"] or stats["used_kv_blocks"]:
        raise RuntimeError(f"Workload leaked requests or KV references: {stats}")
    records.sort(key=lambda r: int(r["request_id"].split("-")[-1]))
    counters = (
        "accepted",
        "completed",
        "cancelled",
        "failed",
        "rejected",
        "steps",
        "generated_tokens",
    )
    summary = summarize(
        records, elapsed, ttft_slo_ms=ttft_slo_ms, itl_slo_ms=itl_slo_ms, e2e_slo_ms=e2e_slo_ms
    )
    summary.update(
        arrival_window_seconds=arrival_window,
        actual_arrival_requests_per_second=len(records) / arrival_window,
    )
    return {
        "summary": summary,
        "manager_stats": stats,
        "workload_counters": {k: stats[k] - baseline[k] for k in counters},
        "requests": records,
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--requests", type=int, default=40)
    parser.add_argument("--rate", type=float, default=10)
    parser.add_argument("--arrivals", choices=["fixed", "poisson", "burst"], default="poisson")
    parser.add_argument("--short-len", type=int, default=32)
    parser.add_argument("--long-len", type=int, default=256)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--token-budget", type=int, default=64)
    parser.add_argument("--max-sequences", type=int, default=8)
    parser.add_argument("--capacity", type=int, default=32)
    parser.add_argument("--kv-blocks", type=int, default=256)
    parser.add_argument("--cancel-every", type=int, default=0)
    parser.add_argument("--timeout-every", type=int, default=0)
    parser.add_argument("--request-timeout", type=float, default=0.05)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--no-chunked", action="store_true")
    parser.add_argument("--cuda-graph", action="store_true")
    parser.add_argument("--prefill-scheduler", choices=["fifo", "fair"], default="fifo")
    parser.add_argument("--prefill-chunk", type=int)
    parser.add_argument("--aging-steps", type=int, default=8)
    parser.add_argument("--ttft-slo-ms", type=float, default=1000)
    parser.add_argument("--itl-slo-ms", type=float, default=100)
    parser.add_argument("--e2e-slo-ms", type=float, default=10000)
    parser.add_argument("--warmup-batch", type=int, default=4)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/online.json"))
    args = parser.parse_args()
    if args.warmup_batch < 1:
        parser.error("warmup-batch must be positive")
    if args.no_chunked and (args.prefill_scheduler != "fifo" or args.prefill_chunk is not None):
        parser.error("fairness and prefill-chunk require chunked prefill")
    if args.aging_steps < 1 or (args.prefill_chunk is not None and args.prefill_chunk < 1):
        parser.error("aging-steps and prefill-chunk must be positive")
    if any(
        not math.isfinite(v) or v <= 0 for v in (args.ttft_slo_ms, args.itl_slo_ms, args.e2e_slo_ms)
    ):
        parser.error("SLO thresholds must be finite and positive")
    if not 1 <= args.requests <= 200 or not math.isfinite(args.rate) or args.rate <= 0:
        parser.error("requests must be 1..200 and rate finite and positive")
    if (
        min(
            args.short_len,
            args.long_len,
            args.max_tokens,
            args.token_budget,
            args.max_sequences,
            args.capacity,
            args.kv_blocks,
        )
        < 1
        or min(args.cancel_every, args.timeout_every) < 0
    ):
        parser.error("lengths and capacities must be positive; cancellation intervals nonnegative")
    if args.max_tokens < 3 or not math.isfinite(args.request_timeout) or args.request_timeout <= 0:
        parser.error("max-tokens must be >=3 and request-timeout finite and positive")
    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    rng = random.Random(args.seed)
    # Separate random inputs avoid prefix reuse obscuring prefill costs.
    prompts = [
        [rng.randrange(100, min(tokenizer.vocab_size, 10000)) for _ in range(n)]
        for n in (args.short_len, args.long_len)
    ]
    model_length = max(args.short_len, args.long_len) + args.max_tokens
    config = {
        "model_name_or_path": args.model,
        "max_model_length": model_length,
        "max_num_batched_tokens": max(args.token_budget, model_length)
        if args.no_chunked
        else args.token_budget,
        "max_num_sequences": args.max_sequences,
        "block_size": 16,
        "max_cached_blocks": args.kv_blocks,
        "enable_chunked_prefill": not args.no_chunked,
        "enable_prefix_caching": False,
        "enforce_eager": not args.cuda_graph,
        "prefill_scheduler": args.prefill_scheduler,
        "max_prefill_chunk_tokens": args.prefill_chunk,
        "prefill_aging_steps": args.aging_steps,
    }
    with ContinuousBatching(
        config, max_pending_requests=args.capacity, max_buffered_tokens=args.max_tokens + 1
    ) as manager:
        for prompt in prompts:
            manager.submit(
                prompt, SamplingParams(max_tokens=args.max_tokens, ignore_eos=True)
            ).result()
        # Exercise dynamic mixed shapes before measuring the arrival stream.
        run_load(
            manager,
            prompts,
            count=min(args.warmup_batch, args.capacity),
            rate=args.rate,
            arrivals="burst",
            seed=args.seed,
            max_tokens=args.max_tokens,
        )
        torch.cuda.reset_peak_memory_stats()
        result = run_load(
            manager,
            prompts,
            count=args.requests,
            rate=args.rate,
            arrivals=args.arrivals,
            seed=args.seed,
            max_tokens=args.max_tokens,
            cancel_every=args.cancel_every,
            timeout_every=args.timeout_every,
            request_timeout=args.request_timeout,
            ttft_slo_ms=args.ttft_slo_ms,
            itl_slo_ms=args.itl_slo_ms,
            e2e_slo_ms=args.e2e_slo_ms,
        )
        result["peak_allocated_mib"] = torch.cuda.max_memory_allocated() / 2**20
    result.update(
        config=config,
        arguments={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        gpu=torch.cuda.get_device_name(),
        torch=torch.__version__,
        measurement="in-process open-loop; no HTTP; latency uses worker timestamps; throughput includes drain",
    )
    from myvllm.config import resolve_model_config

    resolved = resolve_model_config(config)
    resolved["dtype"] = str(resolved["dtype"]).removeprefix("torch.")
    resolved["max_cached_blocks"] = (
        result["manager_stats"]["free_kv_blocks"] + result["manager_stats"]["used_kv_blocks"]
    )
    result = experiment_report(
        result,
        model=args.model,
        engine_config=resolved,
        workload={k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        measurement={
            "warmup": "two prompts then burst",
            "warmup_batch": args.warmup_batch,
            "repeats": 1,
            "includes_initialization": False,
            "includes_drain": True,
            "includes_http": False,
            "latency_clock": "worker perf_counter",
        },
    )
    save_report(args.output, result)
    print(json.dumps(result["summary"], ensure_ascii=False, indent=2))
    print(f"Saved {args.output}")
    if result["summary"]["outcomes"].get("failed"):
        raise SystemExit("Workload contained failed requests; inspect output")


if __name__ == "__main__":
    main()
