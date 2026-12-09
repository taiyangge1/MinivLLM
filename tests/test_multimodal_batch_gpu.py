"""Batch isolation, split image spans, recomputation and visual-cache lifetime."""

import importlib.util
import os
import tempfile
import unittest
from pathlib import Path

import torch

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

from PIL import Image

from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM, MultimodalRequest
from myvllm.utils.context import get_context

DATA = Path(__file__).resolve().parents[1] / "benchmarks/multimodal/data"
PARAMS = SamplingParams(temperature=0, max_tokens=12, ignore_eos=True)


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_VLM_MODEL"),
    "CUDA and local Qwen3-VL checkpoint required",
)
class MultimodalBatchGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.events = []
        cls.engine = MultimodalLLM(
            os.environ["MINIVLLM_VLM_MODEL"],
            max_model_length=256,
            max_num_sequences=4,
            max_pending_requests=8,
            enable_chunked_prefill=True,
            max_num_batched_tokens=31,
            max_prefill_chunk_tokens=17,
            vision_cache_bytes=4 * 2**20,
            vision_cache_entries=2,
            trace_callback=cls.events.append,
        )

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()

    def tearDown(self):
        e = self.engine
        if not e.closed:
            for rid in list(e.requests):
                e.cancel(rid)
            e.completed.clear()
            e.clear_vision_cache()
            self.assertFalse(e.runner.states)
            self.assertIsNone(e.runner.prepared)
            self.assertIsNone(get_context().positions)
            self.assertTrue(all(b.ref_count == 0 for b in e.scheduler.block_manager.blocks))
            self.assertEqual(
                len(e.scheduler.block_manager.free_block_ids), e.config["max_cached_blocks"]
            )

    def sample_requests(self):
        return [
            MultimodalRequest("Describe briefly.", DATA / name)
            for name in ["chart.png", "chart-red.png", "wide.png", "tall.png"]
        ] + [MultimodalRequest("Reply hello.")]

    def test_chunked_batch_matches_full_prefill_and_reordered_graph_padding(self):
        e = self.engine
        reqs = self.sample_requests()
        # Same loaded weights, current source; switch only scheduler policy.
        e.scheduler.enable_chunked_prefill = False
        e.scheduler.max_num_batched_tokens = 1024
        e.runner.config["enable_chunked_prefill"] = False
        e.runner.enforce_eager = True
        try:
            expected = [e.generate(r, PARAMS)["token_ids"] for r in reqs]
        finally:
            e.scheduler.enable_chunked_prefill = True
            e.scheduler.max_num_batched_tokens = 31
            e.runner.config["enable_chunked_prefill"] = True
            e.runner.enforce_eager = False
        self.events.clear()
        actual = e.generate_batch(reqs, PARAMS)
        self.assertEqual([r["token_ids"] for r in actual], expected)
        self.assertTrue(any(x["event"] == "prefill_chunk" for x in self.events))
        self.assertTrue(any(x.get("phase") == "mixed" for x in self.events))
        self.assertTrue(
            any(x.get("phase") == "decode" and len(x["sequences"]) > 1 for x in self.events)
        )
        for x in self.events:
            if x["event"] == "scheduled":
                self.assertLessEqual(sum(s["num_scheduled_tokens"] for s in x["sequences"]), 31)
        # Exercise 4->3->1 graph batches and same-grid red/blue feature isolation.
        for indices in [[3, 2, 1, 0], [1, 0, 4], [0]]:
            result = e.generate_batch([reqs[i] for i in indices], PARAMS)
            self.assertEqual([r["token_ids"] for r in result], [expected[i] for i in indices])
        self.assertGreater(e.runner.graph_batch_counts.get(3, 0), 0)

    def test_late_arrival_cancel_and_admission_result_consumption(self):
        e = self.engine
        target = MultimodalRequest("What color is the circle?", DATA / "chart.png")
        expected = e.generate(target, PARAMS)["token_ids"]
        rid = e.add_request(target, PARAMS)
        while not e.requests[rid]["times"]:
            e.step_batch()
        neighbor = e.add_request(MultimodalRequest("Read this.", DATA / "wide.png"), PARAMS)
        e.step_batch()
        self.assertTrue(e.cancel(neighbor))
        self.assertEqual(e.pop_result(neighbor)["finish_reason"], "cancelled")
        self.assertFalse(e.cancel(neighbor))
        while rid in e.requests:
            e.step_batch()
        self.assertEqual(e.pop_result(rid)["token_ids"], expected)
        # Deferred vision: cancelling a waiting request must not encode an image.
        before = e.cache_stats()["vision_forward_calls"]
        ids = [e.add_request(target, PARAMS) for _ in range(8)]
        with self.assertRaises(RuntimeError):
            e.add_request(target, PARAMS)
        for i in ids:
            self.assertTrue(e.cancel(i))
        self.assertEqual(before, e.cache_stats()["vision_forward_calls"])
        with self.assertRaises(RuntimeError):
            e.add_request(target, PARAMS)
        for i in ids:
            e.pop_result(i)

    def test_cache_hit_same_path_mutation_eviction_and_clear_pins(self):
        e = self.engine
        e.clear_vision_cache()
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / "mutable.png"
            with Image.open(DATA / "chart.png") as image:
                image.save(path)
            request = MultimodalRequest("What color is the circle?", path)
            cold = e.generate(request, PARAMS)
            calls = e.cache_stats()["vision_forward_calls"]
            warm = e.generate(request, PARAMS)
            self.assertEqual(cold["token_ids"], warm["token_ids"])
            self.assertTrue(warm["metrics"]["vision_cache_hit"])
            self.assertEqual(calls, e.cache_stats()["vision_forward_calls"])
            with Image.open(DATA / "chart-red.png") as image:
                image.save(path)
            red = e.generate(request, PARAMS)
            self.assertFalse(red["metrics"]["vision_cache_hit"])
            self.assertNotEqual(cold["token_ids"], red["token_ids"])
        # Clear and eviction while a request owns features must preserve that request.
        rid = e.add_request(MultimodalRequest("Describe briefly.", DATA / "chart.png"), PARAMS)
        e.step_batch()
        e.clear_vision_cache()
        while e.requests:
            e.step_batch()
        result = e.pop_result(rid)
        uncached = e.generate(MultimodalRequest("Describe briefly.", DATA / "chart.png"), PARAMS)
        self.assertEqual(result["token_ids"], uncached["token_ids"])
        for name in ["wide.png", "tall.png", "chart-red.png"]:
            e.generate(MultimodalRequest("Describe briefly.", DATA / name), PARAMS)
        self.assertGreater(e.cache_stats()["evictions"], 0)
        self.assertLessEqual(e.cache_stats()["entries"], 2)
        self.assertLessEqual(e.cache_stats()["bytes"], 4 * 2**20)

    def test_invalid_batch_rolls_back_admitted_requests(self):
        e = self.engine
        with self.assertRaises(ValueError):
            e.generate_batch([self.sample_requests()[0], MultimodalRequest("x " * 2000)], PARAMS)
        self.assertFalse(e.requests)
        self.assertFalse(e.completed)
        self.assertFalse(e.runner.states)

    def test_different_request_stops_eos_and_context_do_not_stop_neighbors(self):
        e = self.engine
        request = MultimodalRequest("What color is the circle?", DATA / "chart.png")
        natural = e.generate(request, SamplingParams(temperature=0, max_tokens=64))
        n = natural["metrics"]["prompt_tokens"]
        params = [
            SamplingParams(temperature=0, max_tokens=64),
            SamplingParams(temperature=0, max_tokens=32, stop_token_ids=[natural["token_ids"][0]]),
            SamplingParams(temperature=0, max_tokens=32, ignore_eos=True, max_model_length=n + 2),
            PARAMS,
        ]
        outputs = e.generate_batch(
            [request, request, request, MultimodalRequest("Reply hello.")], params
        )
        self.assertEqual(
            [r["finish_reason"] for r in outputs],
            ["eos", "stop_token", "max_model_length", "max_tokens"],
        )
        self.assertEqual(outputs[0]["token_ids"], natural["token_ids"])
        self.assertEqual(len(outputs[1]["token_ids"]), 1)
        self.assertEqual(len(outputs[2]["token_ids"]), 2)
        self.assertEqual(len(outputs[3]["token_ids"]), 12)

    def test_recompute_preemption_reinjects_image_features(self):
        from myvllm.engine.block_manager import BlockManager

        e = self.engine
        requests = self.sample_requests()[:3]
        expected = [e.generate(r, PARAMS)["token_ids"] for r in requests]
        manager = e.scheduler.block_manager
        e.scheduler.block_manager = BlockManager(8, e.settings.block_size)
        self.events.clear()
        try:
            ids = [e.add_request(r, PARAMS) for r in requests]
            steps = 0
            while e.requests:
                e.step_batch()
                steps += 1
                self.assertLess(steps, 200)
            self.assertEqual([e.pop_result(i)["token_ids"] for i in ids], expected)
            self.assertTrue(any(x["event"] == "preempt" for x in self.events))
            self.assertTrue(all(b.ref_count == 0 for b in e.scheduler.block_manager.blocks))
        finally:
            for rid in list(e.requests):
                e.cancel(rid)
            e.completed.clear()
            e.scheduler.block_manager = manager


if __name__ == "__main__":
    unittest.main()
