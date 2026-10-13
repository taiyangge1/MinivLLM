"""Profile scheduler/input CPU work and CUDA execution after workload warmup.

Stage wall timings include instrumentation. Nested inclusive timings overlap;
self_wall_ms subtracts measured child stages. CUDA-event spans include stream
idle/launch gaps. Operator tables provide self device time. Use the separate
unprofiled benchmark for throughput comparisons.
"""

import argparse
import functools
import math
import time
from collections import defaultdict
from pathlib import Path

from benchmark_chunked_prefill import run_workload

from myvllm.utils.experiment import experiment_report, save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--full-prefill", action="store_true")
    parser.add_argument("--short-len", type=int, default=128)
    parser.add_argument("--long-len", type=int, default=1024)
    parser.add_argument("--max-tokens", type=int, default=32)
    parser.add_argument("--num-short", type=int, default=2)
    parser.add_argument("--num-long", type=int, default=2)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--scenario", choices=["batch", "interleaved"], default="interleaved")
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/profile_engine"))
    args = parser.parse_args()
    if (
        min(args.budget, args.short_len, args.long_len, args.num_short, args.num_long, args.warmup)
        < 1
    ):
        parser.error("budget, input lengths, request counts and warmup must be positive")
    if args.max_tokens <= 4:
        parser.error("max-tokens must exceed the injection point (4)")

    import torch

    import myvllm
    from myvllm import LLM, SamplingParams

    length = max(args.short_len, args.long_len) + args.max_tokens
    blocks = args.num_short * math.ceil((args.short_len + args.max_tokens) / 16)
    blocks += args.num_long * math.ceil((args.long_len + args.max_tokens) / 16)
    with LLM(
        {
            "model_name_or_path": args.model,
            "dtype": "bfloat16",
            "max_model_length": length,
            "block_size": 16,
            "max_num_sequences": args.num_short + args.num_long,
            "max_num_batched_tokens": max(4096, length) if args.full_prefill else args.budget,
            "max_cached_blocks": blocks,
            "gpu_memory_utilization": 0.7,
            "enable_chunked_prefill": not args.full_prefill,
            "enforce_eager": True,
        }
    ) as engine:
        if engine.config["max_cached_blocks"] != blocks:
            raise RuntimeError("Insufficient GPU memory for fixed KV capacity")
        pattern = engine.tokenizer.encode(
            "The quick brown fox jumps over the lazy dog. ", add_special_tokens=False
        )
        short = [
            (pattern * math.ceil(args.short_len / len(pattern)))[: args.short_len]
            for _ in range(args.num_short)
        ]
        long = [
            (pattern * math.ceil(args.long_len / len(pattern)))[: args.long_len]
            for _ in range(args.num_long)
        ]
        params = SamplingParams(max_tokens=args.max_tokens, ignore_eos=True)
        for _ in range(args.warmup):
            torch.manual_seed(42)
            run_workload(engine, short, long, params, args.scenario, 4)

        counters = defaultdict(lambda: {"calls": 0, "wall_ms": 0.0, "self_wall_ms": 0.0})
        stack, cuda_spans, projected = [], [], []
        runner = engine.model_runner

        def wrap(owner, attribute, stage, cuda=False):
            original = getattr(owner, attribute)

            @functools.wraps(original)
            def measured(*positional, **keywords):
                frame = {"child_ms": 0.0}
                stack.append(frame)
                pair = None
                if cuda:
                    pair = (
                        torch.cuda.Event(enable_timing=True),
                        torch.cuda.Event(enable_timing=True),
                    )
                    pair[0].record()
                start = time.perf_counter()
                try:
                    with torch.profiler.record_function(f"minivllm/{stage}"):
                        result = original(*positional, **keywords)
                    if stage == "lm_head":
                        projected.append(result.shape[0])
                    return result
                finally:
                    elapsed = (time.perf_counter() - start) * 1000
                    if pair is not None:
                        pair[1].record()
                        cuda_spans.append((stage, pair))
                    stack.pop()
                    counters[stage]["calls"] += 1
                    counters[stage]["wall_ms"] += elapsed
                    counters[stage]["self_wall_ms"] += elapsed - frame["child_ms"]
                    if stack:
                        stack[-1]["child_ms"] += elapsed

            setattr(owner, attribute, measured)

        wrap(engine.scheduler, "schedule", "schedule")
        wrap(engine.scheduler, "postprocess", "postprocess")
        wrap(runner, "prepare_prefill", "prepare_prefill")
        wrap(runner, "prepare_decode", "prepare_decode")
        wrap(runner, "_tensor", "tensor_create_and_h2d_submit")
        wrap(runner, "run", "runner")
        wrap(runner, "run_model", "model_and_head", cuda=True)
        wrap(runner.model, "compute_logits", "lm_head", cuda=True)
        wrap(runner.sampler, "forward", "sample", cuda=True)
        torch.manual_seed(42)
        with torch.profiler.profile(
            activities=[torch.profiler.ProfilerActivity.CPU, torch.profiler.ProfilerActivity.CUDA],
            record_shapes=True,
        ) as profile:
            workload = run_workload(engine, short, long, params, args.scenario, 4)
        torch.cuda.synchronize()
        for stage, (start, end) in cuda_spans:
            counters[stage].setdefault("cuda_span_ms", 0.0)
            counters[stage]["cuda_span_ms"] += start.elapsed_time(end)
        for data in counters.values():
            data["mean_wall_ms"] = data["wall_ms"] / data["calls"]
            data["mean_self_wall_ms"] = data["self_wall_ms"] / data["calls"]
        summary = {
            "source": myvllm.__file__,
            "gpu": torch.cuda.get_device_name(),
            "torch": torch.__version__,
            "settings": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
            "stages": dict(counters),
            "projected_logit_rows": sum(projected),
            "required_logit_rows": workload["completion_tokens"],
            "memory_profile": getattr(runner, "memory_profile", None),
            "workload_result": workload,
        }
        args.output.parent.mkdir(parents=True, exist_ok=True)
        summary_path = Path(f"{args.output}_summary.json")
        summary = experiment_report(
            summary,
            model=args.model,
            engine_config=dict(engine.config),
            workload=summary["settings"],
            measurement={
                "warmup_runs": args.warmup,
                "includes_initialization": False,
                "profiler_enabled": True,
                "purpose": "diagnosis, not throughput",
            },
        )
        save_report(summary_path, summary)
        profile.export_chrome_trace(str(Path(f"{args.output}_trace.json")))
        averages = profile.key_averages(group_by_input_shape=True)
        Path(f"{args.output}_operators.txt").write_text(
            averages.table(sort_by="self_cpu_time_total", row_limit=30)
            + "\n"
            + averages.table(sort_by="self_device_time_total", row_limit=30)
        )
        print("Stage CPU timings (inclusive and exclusive of nested measured stages):")
        for name, data in counters.items():
            print(
                f"{name:<30} calls={data['calls']:>4} "
                f"mean={data['mean_wall_ms']:.3f} ms self={data['mean_self_wall_ms']:.3f} ms"
            )
        print(f"Projected logits: {sum(projected)} rows; required: {workload['completion_tokens']}")
        print(f"Summary: {summary_path.resolve()}")


if __name__ == "__main__":
    main()
