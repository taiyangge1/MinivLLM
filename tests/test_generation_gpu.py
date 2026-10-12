import gc
import os
import unittest

import torch

from myvllm import LLM, ContinuousBatching, SamplingParams


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_TEST_MODEL"), "CUDA and local model required"
)
class GenerationGPUTests(unittest.TestCase):
    def tearDown(self):
        # Independent engines/dtypes can leave compiler-captured GPU buffers.
        # Match the isolation used by the existing chunk/prefix GPU tests.
        torch._dynamo.reset()
        gc.collect()
        torch.cuda.empty_cache()

    def config(self, **kwargs):
        return dict(
            model_name_or_path=os.environ["MINIVLLM_TEST_MODEL"],
            max_model_length=128,
            max_num_batched_tokens=8,
            max_num_sequences=4,
            block_size=4,
            max_cached_blocks=64,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            enforce_eager=True,
            **kwargs,
        )

    def test_seeded_request_is_stable_when_batched_reordered_and_prefix_cached(self):
        prompt, neighbor = list(range(100, 119)), list(range(200, 229))
        params = SamplingParams(
            seed=42, temperature=0.8, top_k=40, top_p=0.9, max_tokens=12, ignore_eos=True
        )
        with LLM(self.config()) as engine:
            alone = engine.generate([prompt], params)["token_ids"][0]
            batched = engine.generate([neighbor, prompt], params)["token_ids"][1]
            reordered = engine.generate([prompt, neighbor], params)["token_ids"][0]
            self.assertEqual(alone, batched)
            self.assertEqual(alone, reordered)
            self.assertGreater(engine.prefix_cache_stats()["hits"], 0)
            greedy = engine.generate(
                [prompt], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
            )
            marker = greedy["text"][0][:6]
            stopped = engine.generate(
                [prompt], SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, stop=marker)
            )
            self.assertEqual(stopped["text"], [""])
            self.assertEqual(stopped["finish_reasons"], ["stop_string"])
            self.assertEqual(stopped["stop_reasons"], [marker])
            token = greedy["token_ids"][0][0]
            token_stopped = engine.generate(
                [prompt],
                SamplingParams(
                    temperature=0, max_tokens=8, ignore_eos=True, stop_token_ids=[token]
                ),
            )
            self.assertEqual(token_stopped["token_ids"], [[token]])
            self.assertEqual(token_stopped["text"], [""])
            self.assertEqual(token_stopped["finish_reasons"], ["stop_token"])

    def test_cancelled_neighbor_does_not_change_seeded_stream_and_stop_text(self):
        prompt = list(range(100, 119))
        params = SamplingParams(seed=23, top_k=30, top_p=0.9, max_tokens=8, ignore_eos=True)
        with ContinuousBatching(self.config()) as manager:
            baseline = manager.submit(prompt, params).result(timeout=60)
            target = manager.submit(prompt, params, stream=True)
            initial = target.next_event(timeout=60)
            neighbor = manager.submit(
                list(range(200, 240)), SamplingParams(max_tokens=30, ignore_eos=True)
            )
            neighbor.cancel()
            events = [initial, *list(target)]
            self.assertEqual(target.result().token_ids, baseline.token_ids)
            self.assertEqual("".join(e.text_delta for e in events), target.result().text)
            self.assertEqual(neighbor.result(timeout=30).finish_reason, "cancelled")
            # A stop string crossing BPE token boundaries, taken from an actual
            # greedy completion; only generated text participates in matching.
            greedy = manager.submit(
                prompt, SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
            ).result(timeout=60)
            marker = greedy.text[: min(6, len(greedy.text))]
            self.assertTrue(marker)
            stopped = manager.submit(
                prompt,
                SamplingParams(temperature=0, max_tokens=8, ignore_eos=True, stop=marker),
                stream=True,
            )
            stopped_events = list(stopped)
            result = stopped.result()
            self.assertEqual(result.finish_reason, "stop_string")
            self.assertEqual(result.text, "")
            self.assertEqual("".join(e.text_delta for e in stopped_events), "")
        self.assertEqual(manager.stats()["used_kv_blocks"], 0)

    def test_transformers_logits_and_greedy_tokens(self):
        from benchmarks.validate_reference import validate

        report = validate(os.environ["MINIVLLM_TEST_MODEL"])
        self.assertTrue(report["passed"], report)


if __name__ == "__main__":
    unittest.main()
