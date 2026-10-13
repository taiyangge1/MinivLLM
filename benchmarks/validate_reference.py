"""Independent Transformers reference: fixed-history logits and free greedy generation."""

import argparse
import gc
import hashlib
import math
import os
import sys
from pathlib import Path

from myvllm.utils.experiment import experiment_report, save_report

# Separate budgets are explicit and reported; do not silently widen on failure.
TOLERANCES = {"float32": (0.005, 0.001), "float16": (0.03, 0.01), "bfloat16": (0.25, 0.03)}
MODES = ("full", "chunked", "mixed", "graph", "prefix", "preempt")


def prompt_cases(tokenizer, suite, position_limit, max_tokens, block_size):
    pattern = tokenizer.encode(
        "Paged KV caches avoid copying existing keys and values. ", add_special_tokens=False
    )
    lengths = (
        [5, 11, 48]
        if suite == "smoke"
        else sorted(
            {
                block_size - 1,
                block_size,
                block_size + 1,
                31,
                32,
                33,
                63,
                64,
                65,
                512,
                1024,
                min(2048, position_limit) - max_tokens - 1,
            }
        )
    )
    return [(pattern * math.ceil(n / len(pattern)))[:n] for n in lengths if n > 0]


def compare_rows(actual, reference, *, atol, rtol):
    import torch

    errors = [(a - b).abs() for a, b in zip(actual, reference)]
    aligned = len(actual) == len(reference) and all(
        torch.allclose(a, b, atol=atol, rtol=rtol) for a, b in zip(actual, reference)
    )
    mismatch = next(
        (
            i
            for i, (a, b) in enumerate(zip(actual, reference))
            if a.argmax().item() != b.argmax().item()
        ),
        None,
    )
    return {
        "logits_aligned": aligned,
        "logits_compared": len(actual),
        "expected_rows": len(reference),
        "max_abs_logit_error": max((e.max().item() for e in errors), default=None),
        "mean_abs_logit_error": torch.cat(errors).mean().item() if errors else None,
        "max_relative_l2_error": max(
            ((a - b).norm() / b.norm().clamp_min(1e-12)).item() for a, b in zip(actual, reference)
        )
        if errors
        else None,
        "first_argmax_mismatch": mismatch,
        "reference_margin_at_mismatch": (
            (reference[mismatch].topk(2).values[0] - reference[mismatch].topk(2).values[1]).item()
            if mismatch is not None
            else None
        ),
    }


def _release():
    import torch

    torch._dynamo.reset()
    gc.collect()
    torch.cuda.empty_cache()


def validate(
    model,
    *,
    dtype="float32",
    max_tokens=8,
    modes=("full", "chunked", "graph"),
    atol=None,
    rtol=None,
    suite="smoke",
    block_size=16,
):
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM, AutoTokenizer

    from myvllm import LLM, SamplingParams

    if not torch.cuda.is_available():
        raise RuntimeError("Reference alignment requires a CUDA GPU; no checks were run")
    if dtype not in TOLERANCES or suite not in {"smoke", "extended"}:
        raise ValueError("Unsupported dtype or suite")
    if not modes or set(modes) - set(MODES) or not 1 <= max_tokens <= 64 or block_size < 2:
        raise ValueError("Invalid modes, max_tokens or block_size")
    atol = TOLERANCES[dtype][0] if atol is None else atol
    rtol = TOLERANCES[dtype][1] if rtol is None else rtol
    if not all(math.isfinite(t) and t >= 0 for t in (atol, rtol)):
        raise ValueError("Tolerances must be finite and nonnegative")
    torch.backends.cuda.matmul.allow_tf32 = False
    hf = AutoConfig.from_pretrained(model)
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = prompt_cases(tokenizer, suite, hf.max_position_embeddings, max_tokens, block_size)
    reference = (
        AutoModelForCausalLM.from_pretrained(
            model, torch_dtype=getattr(torch, dtype), attn_implementation="eager"
        )
        .eval()
        .to("cuda")
    )
    expected, reference_logits = [], []
    with torch.inference_mode():
        for prompt in prompts:
            inputs = torch.tensor([prompt], device="cuda")
            cache, tokens, logits = None, [], []
            for _ in range(max_tokens):
                # Avoid materializing a [long_prompt, vocabulary] logits tensor.
                output = reference(inputs, past_key_values=cache, use_cache=True, logits_to_keep=1)
                row = output.logits[:, -1, :]
                token = row.argmax(-1).item()
                logits.append(row[0].float().cpu())
                tokens.append(token)
                inputs = torch.tensor([[token]], device="cuda")
                cache = output.past_key_values
            expected.append(tokens)
            reference_logits.append(logits)
    del reference, output, cache, row, inputs
    _release()
    results = []
    for mode in modes:
        # Two long requests intentionally overcommit the preemption configuration.
        indices = [len(prompts) - 1] * 2 if mode == "preempt" else list(range(len(prompts)))
        selected = [prompts[i] for i in indices]
        length = max(map(len, selected)) + max_tokens + 1
        blocks = sum(math.ceil((len(p) + max_tokens) / block_size) for p in selected)
        if mode == "preempt":
            blocks = math.ceil(length / block_size) + 1
        config = dict(
            model_name_or_path=model,
            dtype=dtype,
            max_model_length=length,
            max_num_batched_tokens=length if mode == "full" else 32,
            max_num_sequences=len(selected),
            block_size=block_size,
            max_cached_blocks=blocks,
            enable_chunked_prefill=mode != "full",
            enforce_eager=mode != "graph",
            enable_prefix_caching=mode == "prefix",
            gpu_memory_utilization=0.85,
        )
        events = []
        with LLM(
            config,
            trace_callback=lambda event: events.append(
                {"event": event["event"], "phase": event.get("phase")}
            ),
        ) as engine:
            runner = engine.model_runner
            original_run, original_model, original_sampler = (
                runner.run,
                runner.run_model,
                runner.sampler,
            )
            current, captured, targets = [], {}, {}

            def capture_run(seqs, is_prefill, **kwargs):
                current[:] = [
                    s for s in seqs if s.num_cached_tokens + s.num_scheduled_tokens == len(s)
                ]
                return original_run(seqs, is_prefill, **kwargs)

            def capture_model(inputs, is_prefill):
                logits = original_model(inputs, is_prefill)
                if logits is not None:
                    if len(current) != logits.shape[0]:
                        raise RuntimeError("Captured logit rows do not match scheduled requests")
                    for seq, row in zip(current, logits.float().cpu()):
                        captured.setdefault(seq.seq_id, []).append(row.clone())
                return logits

            def force_reference(logits, temperature, **kwargs):
                return torch.tensor(
                    [targets[s.seq_id][s.num_completion_tokens] for s in current],
                    device=logits.device,
                )

            def run(teacher_forcing):
                captured.clear()
                seqs = [
                    engine._make_sequence(
                        p, SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
                    )
                    for p in selected
                ]
                targets.update({s.seq_id: expected[i] for s, i in zip(seqs, indices)})
                runner.run, runner.run_model = capture_run, capture_model
                runner.sampler = force_reference if teacher_forcing else original_sampler
                pending = seqs[1:] if mode == "mixed" else []
                for seq in seqs[:1] if pending else seqs:
                    engine.scheduler.add_sequence(seq)
                while not engine.scheduler.is_finished() or pending:
                    engine.step()
                    if pending and seqs[0].num_completion_tokens:
                        for seq in pending:
                            engine.scheduler.add_sequence(seq)
                        pending = []
                return seqs, {sid: list(rows) for sid, rows in captured.items()}

            try:
                seqs, fixed_logits = run(True)
                if mode == "prefix":
                    # A second fixed-history pass independently checks cached KV reuse.
                    seqs, fixed_logits = run(True)
                free_seqs, _ = run(False)
                rows = []
                for seq, free, index in zip(seqs, free_seqs, indices):
                    expected_tokens = expected[index]
                    tokens = free.completion_token_ids
                    mismatch = next(
                        (i for i, (a, b) in enumerate(zip(tokens, expected_tokens)) if a != b), None
                    )
                    rows.append(
                        {
                            "prompt_tokens": len(prompts[index]),
                            "prompt_sha256": hashlib.sha256(
                                str(prompts[index]).encode()
                            ).hexdigest(),
                            "reference_token_ids": expected_tokens,
                            "actual_token_ids": tokens,
                            "greedy_tokens_match": tokens == expected_tokens,
                            "first_greedy_mismatch": mismatch,
                            **compare_rows(
                                fixed_logits.get(seq.seq_id, []),
                                reference_logits[index],
                                atol=atol,
                                rtol=rtol,
                            ),
                        }
                    )
                phases = sorted({e["phase"] for e in events if e["phase"]})
                preemptions = sum(e["event"] == "preempt" for e in events)
                hits = engine.prefix_cache_stats()["hits"]
                exercised = (
                    (mode != "mixed" or "mixed" in phases)
                    and (mode != "preempt" or preemptions > 0)
                    and (mode != "prefix" or hits > 0)
                    and (mode != "graph" or bool(runner.graphs))
                )
                results.append(
                    {
                        "mode": mode,
                        "config": dict(engine.config),
                        "requests": rows,
                        "kv_released": not engine.scheduler.block_manager.used_block_ids,
                        "observed_phases": phases,
                        "preemptions": preemptions,
                        "prefix_hits": hits,
                        "path_exercised": exercised,
                    }
                )
                print(
                    f"{Path(model).name} {dtype} {mode}: "
                    f"logits={all(q['logits_aligned'] for q in rows)}; "
                    f"max_error={max(q['max_abs_logit_error'] or 0 for q in rows):.6g}; "
                    f"path_exercised={exercised}",
                    file=sys.stderr,
                    flush=True,
                )
            finally:
                runner.run, runner.run_model, runner.sampler = (
                    original_run,
                    original_model,
                    original_sampler,
                )
        _release()
    report = {
        "model": str(model),
        "dtype": dtype,
        "suite": suite,
        "atol": atol,
        "rtol": rtol,
        "max_tokens": max_tokens,
        "results": results,
        "greedy_match_required": dtype == "float32",
        "passed": all(
            r["kv_released"]
            and r["path_exercised"]
            and all(
                q["logits_aligned"] and (q["greedy_tokens_match"] or dtype != "float32")
                for q in r["requests"]
            )
            for r in results
        ),
    }
    return experiment_report(
        report,
        model=model,
        engine_config={"dtype": dtype, "block_size": block_size},
        workload={
            "suite": suite,
            "prompt_lengths": list(map(len, prompts)),
            "max_tokens": max_tokens,
            "modes": list(modes),
        },
        measurement={
            "kind": "correctness",
            "logits": "teacher_forcing_reference_history",
            "free_greedy": "separate diagnostic; FP32 requires identical tokens",
            "atol": atol,
            "rtol": rtol,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.getenv("MINIVLLM_TEST_MODEL"),
        required=not os.getenv("MINIVLLM_TEST_MODEL"),
    )
    parser.add_argument("--dtype", choices=list(TOLERANCES), default="float32")
    parser.add_argument("--suite", choices=["smoke", "extended"], default="smoke")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument("--block-size", type=int, default=16)
    parser.add_argument("--modes", nargs="+", choices=MODES, default=list(MODES))
    parser.add_argument("--atol", type=float)
    parser.add_argument("--rtol", type=float)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/reference_alignment.json")
    )
    args = parser.parse_args()
    report = validate(
        args.model,
        dtype=args.dtype,
        suite=args.suite,
        max_tokens=args.max_tokens,
        block_size=args.block_size,
        modes=args.modes,
        atol=args.atol,
        rtol=args.rtol,
    )
    save_report(args.output, report)
    print(
        f"{args.model} {args.dtype} {args.suite}: passed={report['passed']}; {args.output}",
        flush=True,
    )
    if not report["passed"]:
        raise SystemExit("Reference alignment failed; inspect report")


if __name__ == "__main__":
    main()
