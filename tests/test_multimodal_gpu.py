"""Single-image lifecycle, paged decode, graph position updates and text fallback."""

import importlib.util
import os
import unittest
from pathlib import Path

import torch

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM, MultimodalRequest
from myvllm.utils.context import get_context

DATA = Path(__file__).resolve().parents[1] / "benchmarks/multimodal/data"


@unittest.skipUnless(
    torch.cuda.is_available() and os.getenv("MINIVLLM_VLM_MODEL"),
    "CUDA and local Qwen3-VL checkpoint required",
)
class MultimodalGpuTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.engine = MultimodalLLM(os.environ["MINIVLLM_VLM_MODEL"], enforce_eager=False)

    @classmethod
    def tearDownClass(cls):
        cls.engine.close()
        cls.engine.close()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def assert_released(self):
        e = self.engine
        self.assertIsNone(e.active)
        self.assertIsNone(e.runner.prepared)
        self.assertEqual(
            len(e.scheduler.block_manager.free_block_ids), e.config["max_cached_blocks"]
        )
        self.assertTrue(all(b.ref_count == 0 for b in e.scheduler.block_manager.blocks))
        self.assertIsNone(get_context().positions)

    def test_graph_matches_eager_for_different_grids_and_text(self):
        e = self.engine
        for image in ["chart.png", "wide.png", "tall.png", None]:
            request = MultimodalRequest("Describe briefly.", DATA / image if image else None)
            params = SamplingParams(temperature=0, max_tokens=8, ignore_eos=True)
            e.runner.enforce_eager = True
            expected = e.generate(request, params)
            e.runner.enforce_eager = False
            actual = e.generate(request, params)
            self.assertEqual(actual["token_ids"], expected["token_ids"])
            self.assertEqual(actual["metrics"]["graph_replays"], 7)
            self.assert_released()

    def test_cancel_before_and_after_prefill_and_reuse(self):
        e = self.engine
        request = MultimodalRequest("What color is the circle?", DATA / "chart.png")
        for prefill in (False, True):
            rid = e.add_request(request, SamplingParams(temperature=0, max_tokens=32))
            with self.assertRaises(RuntimeError):
                e.add_request(request)
            if prefill:
                e.step()
                self.assertGreater(len(e.scheduler.block_manager.used_block_ids), 0)
            self.assertTrue(e.cancel(rid))
            self.assertFalse(e.cancel(rid))
            self.assert_released()
        result = e.generate(request, SamplingParams(temperature=0, max_tokens=2))
        self.assertEqual(len(result["token_ids"]), 2)
        self.assert_released()

    def test_same_grid_different_image_changes_answer_without_stale_features(self):
        e = self.engine
        outputs = []
        for image in ("chart.png", "chart-red.png", "chart.png"):
            result = e.generate(
                MultimodalRequest("What color is the circle?", DATA / image),
                SamplingParams(temperature=0, max_tokens=32),
            )
            outputs.append(result)
            self.assert_released()
        self.assertIn("blue", outputs[0]["text"].lower())
        self.assertIn("red", outputs[1]["text"].lower())
        self.assertEqual(outputs[0]["token_ids"], outputs[2]["token_ids"])
        self.assertEqual(
            outputs[0]["metrics"]["prompt_tokens"], outputs[1]["metrics"]["prompt_tokens"]
        )

    def test_eos_stop_and_context_limits(self):
        e = self.engine
        request = MultimodalRequest("What color is the circle?", DATA / "chart.png")
        natural = e.generate(request, SamplingParams(temperature=0, max_tokens=64))
        self.assertEqual(natural["finish_reason"], "eos")
        stopped = e.generate(
            request,
            SamplingParams(
                temperature=0,
                max_tokens=16,
                stop_token_ids=[natural["token_ids"][0]],
            ),
        )
        self.assertEqual(stopped["finish_reason"], "stop_token")
        self.assertEqual(len(stopped["token_ids"]), 1)
        n = natural["metrics"]["prompt_tokens"]
        limited = e.generate(
            request,
            SamplingParams(
                temperature=0,
                max_tokens=32,
                ignore_eos=True,
                max_model_length=n + 2,
            ),
        )
        self.assertEqual(limited["finish_reason"], "max_model_length")
        self.assertEqual(len(limited["token_ids"]), 2)
        with self.assertRaises(ValueError):
            e.add_request(request, SamplingParams(temperature=0, max_model_length=2))
        self.assert_released()

    def test_invalid_request_does_not_poison_engine(self):
        e = self.engine
        with self.assertRaises(ValueError):
            e.add_request(MultimodalRequest("hello"), SamplingParams(temperature=1))
        with self.assertRaises(ValueError):
            e.add_request(MultimodalRequest("x " * 2000))
        self.assert_released()
        e.generate(MultimodalRequest("Reply hello."), SamplingParams(temperature=0, max_tokens=2))
        self.assert_released()
