"""Submit another request while the first one is generating, then cancel it."""

import argparse
import json

from myvllm import ContinuousBatching, SamplingParams


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    args = parser.parse_args()

    from transformers import AutoTokenizer

    # This is a separate client tokenizer; the manager's engine remains private.
    tokenizer = AutoTokenizer.from_pretrained(args.model)

    def chat(text):
        return tokenizer.apply_chat_template(
            [{"role": "user", "content": text}],
            tokenize=True,
            add_generation_prompt=True,
            enable_thinking=False,
        )

    with ContinuousBatching(
        {
            "model_name_or_path": args.model,
            "max_model_length": 512,
            "max_num_batched_tokens": 16,
            "max_num_sequences": 4,
            "block_size": 16,
            "max_cached_blocks": 64,
            "enable_chunked_prefill": True,
            "enable_prefix_caching": True,
            "enforce_eager": True,
        },
        max_pending_requests=16,
    ) as manager:
        first = manager.submit(
            chat("请详细解释 KV Cache 的作用。"),
            SamplingParams(max_tokens=64, ignore_eos=True),
            request_id="first",
            stream=True,
        )
        print("First request's first token:", first.next_event(timeout=60).token_id)
        second = manager.submit(
            chat("用一句话介绍 continuous batching。"),
            SamplingParams(max_tokens=32),
            request_id="second",
            stream=True,
        )
        # Both requests now progress in the background. Consumer order does not
        # decide GPU scheduling; each has its own bounded event buffer.
        for event in second:
            print(json.dumps(vars(event), ensure_ascii=False))
            # text_delta is safe to display; it holds incomplete Unicode and
            # possible stop-marker prefixes until their meaning is known.
        print("Second answer:", second.result().text)
        print("Cancel first:", first.cancel())
        print("First finish reason:", first.result(timeout=30).finish_reason)
        print("Stats:", json.dumps(manager.stats(), ensure_ascii=False))


if __name__ == "__main__":
    main()
