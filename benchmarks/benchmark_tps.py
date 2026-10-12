"""Fair offline throughput benchmark; each backend runs in its own process.

Identical chat tokens, dtype, generation length and warmups are used. Throughput
counts completion tokens only and excludes initialization/JIT warmup. This reports
end-to-end generation time (including prefill), not decode-only kernel speed.
"""

import argparse
import json
import subprocess
import sys
import time


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--backend", choices=["minivllm", "vllm", "transformers", "all"], default="minivllm"
    )
    parser.add_argument("--model", default="Qwen/Qwen3-0.6B")
    parser.add_argument("--max-tokens", type=int, default=64)
    parser.add_argument("--warmup", type=int, default=2)
    parser.add_argument("--batch-size", type=int, default=3)
    args = parser.parse_args()
    if args.max_tokens < 1 or args.batch_size < 1 or args.warmup < 0:
        parser.error("max-tokens and batch-size must be positive, warmup nonnegative")
    if args.backend == "all":
        # Process isolation guarantees weights and allocator reservations from one
        # implementation do not consume the next implementation's memory budget.
        for backend in ["minivllm", "vllm", "transformers"]:
            subprocess.run(
                [
                    sys.executable,
                    __file__,
                    "--backend",
                    backend,
                    "--model",
                    args.model,
                    "--max-tokens",
                    str(args.max_tokens),
                    "--warmup",
                    str(args.warmup),
                    "--batch-size",
                    str(args.batch_size),
                ],
                check=True,
            )
        return

    import torch
    from transformers import AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(args.model)
    prompts = ["Introduce yourself.", "List primes below 100.", "Explain machine learning."]
    token_ids = [
        tokenizer.apply_chat_template(
            [{"role": "user", "content": prompts[i % len(prompts)]}],
            tokenize=True,
            add_generation_prompt=True,
        )
        for i in range(args.batch_size)
    ]
    model_limit = max(map(len, token_ids)) + args.max_tokens
    close = lambda: None
    if args.backend == "minivllm":
        from myvllm import LLM, SamplingParams

        model = LLM(
            dict(
                model_name_or_path=args.model,
                dtype="float16",
                enforce_eager=True,
                gpu_memory_utilization=0.7,
                max_model_length=model_limit,
                max_num_batched_tokens=max(4096, model_limit),
                max_num_sequences=args.batch_size,
            )
        )
        params = SamplingParams(temperature=0.6, max_tokens=args.max_tokens, ignore_eos=True)
        generate = lambda: model.generate(token_ids, params)["token_ids"]
        close = model.close
    elif args.backend == "vllm":
        from vllm import LLM, SamplingParams

        model = LLM(
            model=args.model,
            dtype="float16",
            enforce_eager=True,
            gpu_memory_utilization=0.7,
            max_model_len=model_limit,
        )
        params = SamplingParams(temperature=0.6, max_tokens=args.max_tokens, ignore_eos=True)
        inputs = [{"prompt_token_ids": ids} for ids in token_ids]
        generate = lambda: [
            output.outputs[0].token_ids for output in model.generate(inputs, params, use_tqdm=False)
        ]
    else:
        from transformers import AutoModelForCausalLM

        model = (
            AutoModelForCausalLM.from_pretrained(args.model, torch_dtype=torch.float16)
            .cuda()
            .eval()
        )
        tokenizer.padding_side = "left"
        if tokenizer.pad_token_id is None:
            tokenizer.pad_token_id = tokenizer.eos_token_id
        inputs = tokenizer.pad({"input_ids": token_ids}, return_tensors="pt").to("cuda")
        prompt_width = inputs["input_ids"].shape[1]

        def generate():
            with torch.inference_mode():
                outputs = model.generate(
                    **inputs,
                    do_sample=True,
                    temperature=0.6,
                    top_k=0,
                    top_p=1.0,
                    max_new_tokens=args.max_tokens,
                    min_new_tokens=args.max_tokens,
                    pad_token_id=tokenizer.pad_token_id,
                )
            return outputs[:, prompt_width:].tolist()

    try:
        for _ in range(args.warmup):
            generate()
        torch.cuda.synchronize()
        start = time.perf_counter()
        output = generate()
        torch.cuda.synchronize()
        elapsed = time.perf_counter() - start
        count = sum(map(len, output))
        if count != args.batch_size * args.max_tokens:
            raise RuntimeError(
                f"Backend produced {count} tokens; expected identical fixed output lengths"
            )
        print(
            json.dumps(
                dict(
                    backend=args.backend,
                    completion_tokens=count,
                    seconds=elapsed,
                    tokens_per_second=count / elapsed,
                )
            )
        )
    finally:
        close()


if __name__ == "__main__":
    main()
