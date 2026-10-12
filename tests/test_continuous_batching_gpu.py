import os
import unittest

import torch

from myvllm import ContinuousBatching, SamplingParams


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_TEST_MODEL"),
    "CUDA and MINIVLLM_TEST_MODEL required",
)
class ContinuousBatchingGPUTests(unittest.TestCase):
    def test_short_arrival_during_long_prefill_has_earlier_first_token_with_fairness(self):
        first_token_steps = {}
        for policy in ("fifo", "fair"):
            events, holder = [], {}

            def trace(event):
                events.append(event)
                # Submit at the first completed chunk boundary, so injection
                # does not depend on client thread wake-up or GPU speed.
                if event["event"] == "prefill_chunk" and "short" not in holder:
                    holder["short"] = holder["manager"].submit(
                        [201], SamplingParams(max_tokens=1, ignore_eos=True)
                    )

            with ContinuousBatching(
                {
                    "model_name_or_path": os.environ["MINIVLLM_TEST_MODEL"],
                    "max_model_length": 128,
                    "max_num_batched_tokens": 2,
                    "max_num_sequences": 4,
                    "block_size": 2,
                    "max_cached_blocks": 32,
                    "enable_chunked_prefill": True,
                    "prefill_scheduler": policy,
                    "max_prefill_chunk_tokens": 2,
                    "enforce_eager": True,
                },
                trace_callback=trace,
            ) as manager:
                holder["manager"] = manager
                long = manager.submit(
                    list(range(100, 116)), SamplingParams(max_tokens=2, ignore_eos=True)
                )
                self.assertEqual(len(long.result(timeout=60).token_ids), 2)
                self.assertEqual(len(holder["short"].result(timeout=60).token_ids), 1)
            enqueue = next(
                e
                for e in events
                if e["event"] == "enqueue" and e["sequences"][0]["num_prompt_tokens"] == 1
            )
            sid = enqueue["sequences"][0]["seq_id"]
            first_token_steps[policy] = next(
                e["step"]
                for e in events
                if e["event"] == "token" and e["sequences"][0]["seq_id"] == sid
            )
            self.assertEqual(manager.stats()["used_kv_blocks"], 0)
        self.assertEqual(first_token_steps, {"fifo": 9, "fair": 2})

    def test_live_arrival_stream_cancel_and_prefix_cache(self):
        events = []
        with ContinuousBatching(
            {
                "model_name_or_path": os.environ["MINIVLLM_TEST_MODEL"],
                "max_model_length": 128,
                "max_num_batched_tokens": 8,
                "max_num_sequences": 4,
                "block_size": 4,
                "max_cached_blocks": 32,
                "enable_chunked_prefill": True,
                "enable_prefix_caching": True,
                "prefill_scheduler": "fair",
                "max_prefill_chunk_tokens": 2,
                "prefill_aging_steps": 3,
                "enforce_eager": True,
            },
            trace_callback=events.append,
            max_buffered_tokens=128,
        ) as manager:
            first = manager.submit(
                list(range(100, 111)), SamplingParams(max_tokens=64, ignore_eos=True), stream=True
            )
            initial = first.next_event(timeout=60)
            self.assertIsNotNone(initial.token_id)
            second = manager.submit(
                list(range(100, 111)) + [201],
                SamplingParams(max_tokens=4, ignore_eos=True),
                stream=True,
            )
            second_events = list(second)
            self.assertEqual(sum(e.token_id is not None for e in second_events), 4)
            self.assertEqual(second.result().finish_reason, "max_tokens")
            self.assertTrue(first.cancel())
            result = first.result(timeout=10)
            self.assertEqual(result.finish_reason, "cancelled")
            emitted = [initial, *list(first)]
            self.assertEqual(
                tuple(e.token_id for e in emitted if e.token_id is not None), result.token_ids
            )
            self.assertTrue(any(e.get("phase") == "mixed" for e in events))
            self.assertTrue(
                any(e["event"] == "prefix_cache" and e["hit_tokens"] > 0 for e in events)
            )
            # A cancellation must leave the engine usable for subsequent work.
            third = manager.submit([100, 101, 102], SamplingParams(max_tokens=2, ignore_eos=True))
            self.assertEqual(len(third.result(timeout=10).token_ids), 2)
        stats = manager.stats()
        self.assertEqual(stats["completed"], 2)
        self.assertEqual(stats["cancelled"], 1)
        self.assertEqual(stats["unfinished"], 0)
        self.assertEqual(stats["used_kv_blocks"], 0)


if __name__ == "__main__":
    unittest.main()
