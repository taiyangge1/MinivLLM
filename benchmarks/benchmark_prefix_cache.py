"""Compare repeated cold/warm prompts within the same initialized engine.

Cold means clearing prefix identities, not reloading model weights or kernels.
Input tokenization is excluded; TTFT includes scheduling, input preparation and
GPU execution. This workload measures a repeated prompt, not a serving traffic mix.
"""

import argparse
import json
import math
import statistics
import time
from pathlib import Path

from myvllm.utils.experiment import experiment_report, save_report


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--prompt-len", type=int, default=1025)
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--budget", type=int, default=128)
    parser.add_argument("--chunked-prefill", action="store_true")
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=3)
    parser.add_argument("--output", type=Path, default=Path("benchmarks/results/prefix_cache.json"))
    args = parser.parse_args()
    if (
        min(
            args.prompt_len,
            args.max_tokens,
            args.block_size,
            args.budget,
            args.warmup,
            args.repeats,
        )
        < 1
    ):
        parser.error("lengths, budget, warmup and repeats must be positive")

    import torch

    from myvllm import LLM, SamplingParams

    first_token_time = None

    def trace(event):
        nonlocal first_token_time
        if event["event"] == "token" and first_token_time is None:
            first_token_time = time.perf_counter()

    length = args.prompt_len + args.max_tokens
    with LLM(
        dict(
            model_name_or_path=args.model,
            dtype="bfloat16",
            max_model_length=length,
            block_size=args.block_size,
            max_num_sequences=1,
            max_num_batched_tokens=args.budget if args.chunked_prefill else length,
            max_cached_blocks=math.ceil(length / args.block_size) + 4,
            enable_chunked_prefill=args.chunked_prefill,
            enable_prefix_caching=True,
            enforce_eager=True,
        ),
        trace_callback=trace,
    ) as engine:
        pattern = engine.tokenizer.encode(
            "The quick brown fox jumps over the lazy dog. ", add_special_tokens=False
        )
        prompt = (pattern * math.ceil(args.prompt_len / len(pattern)))[: args.prompt_len]
        params = SamplingParams(max_tokens=args.max_tokens, ignore_eos=True)

        def run(cold):
            nonlocal first_token_time
            if cold:
                engine.clear_prefix_cache()
            before = engine.prefix_cache_stats()
            torch.manual_seed(42)
            torch.cuda.synchronize()
            first_token_time = None
            start = time.perf_counter()
            engine.add_prompt(prompt, params)
            computed = 0
            output = None
            while not engine.scheduler.is_finished():
                finished, count, _ = engine.step()
                computed += count
                if finished:
                    output = finished[0][1]
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            after = engine.prefix_cache_stats()
            if output is None or len(output) != args.max_tokens:
                raise RuntimeError("Output length differs from benchmark configuration")
            return dict(
                seconds=elapsed,
                ttft_ms=(first_token_time - start) * 1000,
                tokens_per_second=len(output) / elapsed,
                computed_tokens=computed,
                hit_tokens=after["hit_tokens"] - before["hit_tokens"],
                output_ids=output,
            )

        for _ in range(args.warmup):
            run(True)
            run(False)
        trials = []
        for _ in range(args.repeats):
            cold, warm = run(True), run(False)
            trials.append(
                dict(cold=cold, warm=warm, outputs_equal=cold["output_ids"] == warm["output_ids"])
            )
        summary = {
            mode: {
                key: statistics.median(trial[mode][key] for trial in trials)
                for key in (
                    "seconds",
                    "ttft_ms",
                    "tokens_per_second",
                    "computed_tokens",
                    "hit_tokens",
                )
            }
            for mode in ("cold", "warm")
        }
        report = dict(
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            settings={
                key: str(value) if isinstance(value, Path) else value
                for key, value in vars(args).items()
            },
            summary=summary,
            trials=trials,
            memory_profile=engine.model_runner.memory_profile,
        )
    report = experiment_report(
        report,
        model=args.model,
        engine_config=dict(engine.config),
        workload={"prompt_len": args.prompt_len, "max_tokens": args.max_tokens, "seed": 42},
        measurement={
            "warmup_runs": args.warmup,
            "repeats": args.repeats,
            "includes_initialization": False,
            "includes_prefill": True,
            "cold": "clear prefix identities only",
            "tokenization_included": False,
        },
    )
    save_report(args.output, report)
    print(json.dumps(summary, indent=2))
    print(f"Outputs equal in all trials: {all(t['outputs_equal'] for t in trials)}")
    print(f"Report: {args.output}")


if __name__ == "__main__":
    main()
