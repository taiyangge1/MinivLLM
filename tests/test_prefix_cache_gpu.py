import gc
import os
import unittest

import torch

from myvllm import LLM, SamplingParams


@unittest.skipUnless(
    torch.cuda.is_available() and os.environ.get("MINIVLLM_TEST_MODEL"),
    "CUDA and MINIVLLM_TEST_MODEL required",
)
class PrefixCacheGPUTests(unittest.TestCase):
    def test_cold_warm_outputs_shared_suffixes_and_graphs(self):
        for chunked, eager in ((False, True), (True, True), (True, False)):
            with self.subTest(chunked=chunked, eager=eager):
                events = []
                with LLM(
                    dict(
                        model_name_or_path=os.environ["MINIVLLM_TEST_MODEL"],
                        dtype="float16",
                        max_model_length=64,
                        block_size=4,
                        max_num_sequences=3,
                        max_num_batched_tokens=5 if chunked else 64,
                        max_cached_blocks=24,
                        enable_chunked_prefill=chunked,
                        enable_prefix_caching=True,
                        enforce_eager=eager,
                    ),
                    trace_callback=events.append,
                ) as engine:
                    sampled_logits = []

                    def argmax(logits, temperatures, sampled_logits=sampled_logits):
                        sampled_logits.append(logits.detach().float().cpu())
                        return logits.argmax(dim=-1)

                    engine.model_runner.sampler = argmax
                    params = SamplingParams(max_tokens=4, ignore_eos=True)
                    for length in (13, 12):
                        prompt = list(range(100, 100 + length))
                        engine.clear_prefix_cache()
                        events.clear()
                        sampled_logits.clear()
                        cold = engine.generate([prompt], params)["token_ids"]
                        cold_logits = sampled_logits[:]
                        cold_tokens = sum(
                            s["num_scheduled_tokens"]
                            for e in events
                            if e["event"] == "scheduled"
                            for s in e["sequences"]
                        )
                        events.clear()
                        sampled_logits.clear()
                        warm = engine.generate([prompt], params)["token_ids"]
                        warm_tokens = sum(
                            s["num_scheduled_tokens"]
                            for e in events
                            if e["event"] == "scheduled"
                            for s in e["sequences"]
                        )
                        hits = next(e["hit_tokens"] for e in events if e["event"] == "prefix_cache")
                        self.assertEqual(hits, (length - 1) // 4 * 4)
                        self.assertEqual(cold_tokens - warm_tokens, hits)
                        self.assertEqual(cold, warm)
                        for a, b in zip(cold_logits, sampled_logits):
                            relative = (a - b).norm() / a.norm()
                            self.assertLess(relative.item(), 0.01)
                        self.assertEqual(len(sampled_logits), 4)
                        print(
                            f"prefix chunked={chunked} eager={eager} prompt={length} hit={hits} computed={cold_tokens}->{warm_tokens}",
                            flush=True,
                        )

                    # Two requests attach the same live immutable prefix while
                    # writing distinct tails; compare with uncached execution.
                    prompts = [list(range(100, 112)) + [200], list(range(100, 112)) + [201]]
                    engine.clear_prefix_cache()
                    reference = engine.generate(prompts, params)["token_ids"]
                    events.clear()
                    actual = engine.generate(prompts, params)["token_ids"]
                    self.assertEqual(reference, actual)
                    prefix_events = [e for e in events if e["event"] == "prefix_cache"]
                    self.assertEqual([e["hit_tokens"] for e in prefix_events], [12, 12])
                    tables = [e["sequences"][0]["block_table"] for e in prefix_events]
                    self.assertEqual(tables[0][:3], tables[1][:3])
                    self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 24)
                    self.assertGreater(engine.prefix_cache_stats()["hit_tokens"], 0)
                    engine.clear_prefix_cache()
                    self.assertEqual(engine.prefix_cache_stats()["cached_blocks"], 0)
                del engine, argmax, cold_logits, sampled_logits
                torch._dynamo.reset()
                gc.collect()
                torch.cuda.empty_cache()


if __name__ == "__main__":
    unittest.main()
