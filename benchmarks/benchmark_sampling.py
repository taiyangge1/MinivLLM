"""Paired, fixed-length end-to-end sampling feature cost on the same engine."""

import argparse
import json
import random
import statistics
import subprocess
import sys
import time
from pathlib import Path

from myvllm.utils.experiment import experiment_report, save_report


def worker(args):
    import torch
    from transformers import AutoTokenizer

    from myvllm import LLM, SamplingParams

    class LegacySampler(torch.nn.Module):
        # Original repository sampler, retained verbatim mathematically. This
        # isolates sampler changes, not an old-versus-new whole-project comparison.
        @torch.compile
        def forward(self, logits, temperature):
            logits /= temperature.unsqueeze(-1)
            probs = torch.softmax(logits, dim=-1)
            return probs.div_(torch.empty_like(probs).exponential_(1).clamp_min_(1e-10)).argmax(
                dim=-1
            )

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    pattern = tokenizer.encode("Explain how a paged KV cache works. ", add_special_tokens=False)
    prompt = (pattern * (args.prompt_len // len(pattern) + 1))[: args.prompt_len]
    prompts = [prompt.copy() for _ in range(args.batch)]
    shared = dict(max_tokens=args.max_tokens, ignore_eos=True)
    cases = {
        "legacy_sampler": SamplingParams(**shared),
        "default": SamplingParams(**shared),
        "greedy": SamplingParams(temperature=0, **shared),
        "seed": SamplingParams(seed=42, **shared),
        "top_k_top_p": SamplingParams(top_k=40, top_p=0.9, **shared),
        "top_k_top_p_seed": SamplingParams(top_k=40, top_p=0.9, seed=42, **shared),
        "stop_no_match": SamplingParams(stop="<MINIVLLM_BENCH_STOP_7e19c23b>", **shared),
    }
    config = dict(
        model_name_or_path=args.model,
        dtype="bfloat16",
        max_model_length=args.prompt_len + args.max_tokens + 1,
        max_num_batched_tokens=64,
        max_num_sequences=args.batch,
        block_size=16,
        max_cached_blocks=args.batch * ((args.prompt_len + args.max_tokens + 15) // 16),
        enable_chunked_prefill=True,
        enable_prefix_caching=False,
        enforce_eager=args.execution == "eager",
    )
    trials = {name: [] for name in cases}
    with LLM(config) as engine:
        modern, legacy = engine.model_runner.sampler, LegacySampler()

        def run(name, timed):
            engine.model_runner.sampler = legacy if name == "legacy_sampler" else modern
            # Global seed outside timing stabilizes unseeded benchmark workloads.
            torch.manual_seed(42)
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            start = time.perf_counter()
            result = engine.generate(prompts, cases[name])
            torch.cuda.synchronize()
            elapsed = time.perf_counter() - start
            count = sum(map(len, result["token_ids"]))
            if count != args.batch * args.max_tokens or any(
                reason != "max_tokens" for reason in result["finish_reasons"]
            ):
                raise RuntimeError(f"{name}: fixed-length workload stopped early")
            if engine.scheduler.block_manager.used_block_ids:
                raise RuntimeError("KV references leaked")
            if timed:
                trials[name].append(
                    dict(
                        seconds=elapsed,
                        tokens=count,
                        tokens_per_second=count / elapsed,
                        peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                    )
                )

        for name in cases:
            for _ in range(args.warmup):
                run(name, False)
        rng = random.Random(2026)
        for _ in range(args.repeats):
            order = list(cases)
            rng.shuffle(order)
            for name in order:
                run(name, True)
        rows = []
        for name, samples in trials.items():
            seconds = statistics.median(s["seconds"] for s in samples)
            rows.append(
                dict(
                    case=name,
                    median_seconds=seconds,
                    tokens_per_second=args.batch * args.max_tokens / seconds,
                    min_seconds=min(s["seconds"] for s in samples),
                    max_seconds=max(s["seconds"] for s in samples),
                    trials=samples,
                )
            )
        baseline = next(r for r in rows if r["case"] == "default")
        for row in rows:
            row["tps_change_vs_default_pct"] = (
                row["tokens_per_second"] / baseline["tokens_per_second"] - 1
            ) * 100
            row["time_change_vs_default_pct"] = (
                row["median_seconds"] / baseline["median_seconds"] - 1
            ) * 100
        report = dict(
            gpu=torch.cuda.get_device_name(),
            torch=torch.__version__,
            config=config,
            batch=args.batch,
            execution=args.execution,
            warmup=args.warmup,
            repeats=args.repeats,
            prompt_tokens=args.prompt_len,
            completion_tokens_per_request=args.max_tokens,
            memory_profile=engine.model_runner.memory_profile,
            results=rows,
        )
    report = experiment_report(
        report,
        model=args.model,
        engine_config=dict(engine.config),
        workload={
            "batch": args.batch,
            "prompt_len": args.prompt_len,
            "max_tokens": args.max_tokens,
            "trial_order_seed": 2026,
        },
        measurement={
            "warmup_runs": args.warmup,
            "repeats": args.repeats,
            "includes_initialization": False,
            "includes_prefill": True,
            "trial_order": "shuffled",
            "aggregation": "median",
        },
    )
    save_report(args.output, report)
    print(
        json.dumps(
            {
                "batch": args.batch,
                "execution": args.execution,
                "results": [{k: v for k, v in row.items() if k != "trials"} for row in rows],
            }
        ),
        flush=True,
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--batch-sizes", type=int, nargs="+", default=[1, 8])
    parser.add_argument(
        "--executions", nargs="+", choices=["eager", "graph"], default=["eager", "graph"]
    )
    parser.add_argument("--prompt-len", type=int, default=32)
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--repeats", type=int, default=7)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/sampling_features.json")
    )
    parser.add_argument("--worker", action="store_true", help=argparse.SUPPRESS)
    parser.add_argument("--batch", type=int, default=1, help=argparse.SUPPRESS)
    parser.add_argument(
        "--execution", choices=["eager", "graph"], default="eager", help=argparse.SUPPRESS
    )
    args = parser.parse_args()
    if (
        min(
            args.batch_sizes
            + [args.batch, args.prompt_len, args.max_tokens, args.warmup, args.repeats]
        )
        < 1
    ):
        parser.error("sizes, warmup and repeats must be positive")
    if args.worker:
        worker(args)
        return
    reports = []
    for execution in args.executions:
        for batch in args.batch_sizes:
            path = args.output.with_name(f"{args.output.stem}_{execution}_b{batch}.json")
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--worker",
                    "--model",
                    args.model,
                    "--batch",
                    str(batch),
                    "--execution",
                    execution,
                    "--prompt-len",
                    str(args.prompt_len),
                    "--max-tokens",
                    str(args.max_tokens),
                    "--warmup",
                    str(args.warmup),
                    "--repeats",
                    str(args.repeats),
                    "--output",
                    str(path),
                ],
                check=True,
            )
            reports.append(json.loads(path.read_text()))
    report = experiment_report(
        {
            "method": "Fixed-length paired sampling ablation; shuffled trials; isolated configurations.",
            "legacy_scope": "Original sampler math on current engine, not old whole-engine performance.",
            "results": reports,
        },
        model=args.model,
        workload={
            "batch_sizes": args.batch_sizes,
            "executions": args.executions,
            "prompt_len": args.prompt_len,
            "max_tokens": args.max_tokens,
        },
        measurement={
            "warmup_runs": args.warmup,
            "repeats": args.repeats,
            "includes_initialization": False,
            "includes_prefill": True,
        },
    )
    save_report(args.output, report)


if __name__ == "__main__":
    main()
