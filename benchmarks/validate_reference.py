"""Compare raw logits and greedy tokens against local Transformers inference."""

import argparse
import gc
import json
import os
from pathlib import Path


def validate(
    model,
    *,
    dtype="float32",
    max_tokens=8,
    modes=("full", "chunked", "graph"),
    atol=0.005,
    rtol=0.001,
):
    import torch
    import transformers
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from myvllm import LLM, SamplingParams

    torch.backends.cuda.matmul.allow_tf32 = False
    tokenizer = AutoTokenizer.from_pretrained(model)
    prompts = [
        tokenizer.encode(s, add_special_tokens=False)
        for s in ("Explain what a KV cache is in one sentence.", "The capital of France is")
    ]
    pattern = tokenizer.encode(
        "Paged KV caches avoid copying existing keys and values. ", add_special_tokens=False
    )
    prompts.append((pattern * 8)[:48])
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
                output = reference(inputs, past_key_values=cache, use_cache=True)
                row = output.logits[:, -1, :]
                token = row.argmax(-1).item()
                logits.append(row[0].float().cpu())
                tokens.append(token)
                inputs = torch.tensor([[token]], device="cuda")
                cache = output.past_key_values
            expected.append(tokens)
            reference_logits.append(logits)
    # Release the independent model before custom-engine profiling/allocation.
    del reference, output, cache, row
    gc.collect()
    torch.cuda.empty_cache()
    results = []
    for mode in modes:
        config = dict(
            model_name_or_path=model,
            dtype=dtype,
            max_model_length=128,
            max_num_batched_tokens=128 if mode == "full" else 8,
            max_num_sequences=3,
            block_size=4,
            max_cached_blocks=64,
            enable_chunked_prefill=mode != "full",
            enforce_eager=mode != "graph",
        )
        with LLM(config) as engine:
            captured, current = {}, []
            runner = engine.model_runner
            original_run, original_model = runner.run, runner.run_model

            def capture_run(seqs, is_prefill, **kwargs):
                current[:] = [
                    s.seq_id for s in seqs if s.num_cached_tokens + s.num_scheduled_tokens == len(s)
                ]
                return original_run(seqs, is_prefill, **kwargs)

            def capture_model(inputs, is_prefill):
                logits = original_model(inputs, is_prefill)
                if logits is not None:
                    for sid, row in zip(current, logits.float().cpu()):
                        captured.setdefault(sid, []).append(row.clone())
                return logits

            runner.run, runner.run_model = capture_run, capture_model
            seqs = [
                engine._make_sequence(
                    p, SamplingParams(temperature=0, max_tokens=max_tokens, ignore_eos=True)
                )
                for p in prompts
            ]
            for seq in seqs:
                engine.scheduler.add_sequence(seq)
            while not engine.scheduler.is_finished():
                engine.step()
            rows = []
            for i, seq in enumerate(seqs):
                got = captured[seq.seq_id]
                errors = [(a - b).abs() for a, b in zip(got, reference_logits[i])]
                aligned = len(got) == max_tokens and all(
                    torch.allclose(a, b, atol=atol, rtol=rtol)
                    for a, b in zip(got, reference_logits[i])
                )
                rows.append(
                    {
                        "prompt_tokens": len(prompts[i]),
                        "reference_token_ids": expected[i],
                        "actual_token_ids": seq.completion_token_ids,
                        "greedy_tokens_match": seq.completion_token_ids == expected[i],
                        "logits_aligned": aligned,
                        "logits_compared": len(got),
                        "max_abs_logit_error": max(e.max().item() for e in errors),
                        "mean_abs_logit_error": torch.cat(errors).mean().item(),
                    }
                )
            results.append(
                {
                    "mode": mode,
                    "config": config,
                    "requests": rows,
                    "kv_released": not engine.scheduler.block_manager.used_block_ids,
                }
            )
        gc.collect()
        torch.cuda.empty_cache()
    return {
        "model": str(model),
        "dtype": dtype,
        "gpu": torch.cuda.get_device_name(),
        "torch": torch.__version__,
        "transformers": transformers.__version__,
        "atol": atol,
        "rtol": rtol,
        "max_tokens": max_tokens,
        "results": results,
        "passed": all(
            r["kv_released"]
            and all(q["greedy_tokens_match"] and q["logits_aligned"] for q in r["requests"])
            for r in results
        ),
    }


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--model",
        default=os.getenv("MINIVLLM_TEST_MODEL"),
        required=not os.getenv("MINIVLLM_TEST_MODEL"),
    )
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], default="float32")
    parser.add_argument("--max-tokens", type=int, default=8)
    parser.add_argument(
        "--modes",
        nargs="+",
        choices=["full", "chunked", "graph"],
        default=["full", "chunked", "graph"],
    )
    parser.add_argument("--atol", type=float, default=0.005)
    parser.add_argument("--rtol", type=float, default=0.001)
    parser.add_argument(
        "--output", type=Path, default=Path("benchmarks/results/reference_alignment.json")
    )
    args = parser.parse_args()
    if not 1 <= args.max_tokens <= 64 or args.atol < 0 or args.rtol < 0:
        parser.error("max-tokens must be 1..64 and tolerances nonnegative")
    report = validate(
        args.model,
        dtype=args.dtype,
        max_tokens=args.max_tokens,
        modes=args.modes,
        atol=args.atol,
        rtol=args.rtol,
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    args.output.write_text(json.dumps(report, ensure_ascii=False, indent=2) + "\n")
    print(json.dumps(report, ensure_ascii=False, indent=2))
    if not report["passed"]:
        raise SystemExit("Reference alignment failed; inspect report")


if __name__ == "__main__":
    main()
