"""CPU-only validation for VL quantization scope and fixed data."""

import importlib.util
import json
import tempfile
import unittest
from pathlib import Path

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

import torch
from transformers.models.qwen3_vl.configuration_qwen3_vl import Qwen3VLVisionConfig

from benchmarks.multimodal.run_quantization import normalize, score
from myvllm.multimodal.config import MultimodalConfig
from myvllm.multimodal.model import GemvPatchEmbed
from myvllm.multimodal.runner import validate_vl_awq_calibration


class MultimodalQuantizationTests(unittest.TestCase):
    def test_quantization_limits(self):
        with tempfile.TemporaryDirectory() as model:
            for kwargs in [
                dict(weight_quantization="rtn"),
                dict(weight_quantization="awq"),
                dict(weight_group_size=64),
                dict(kv_cache_quantization="int8"),
                dict(kv_cache_quantization="kivi", kv_cache_bits=3),
                dict(kv_cache_quantization="kivi", kv_cache_residual_tokens=33),
                dict(kv_cache_quantization="kivi", kv_cache_group_size=64),
            ]:
                with self.subTest(kwargs=kwargs), self.assertRaises(ValueError):
                    MultimodalConfig(model, **kwargs)
            for bits in (2, 4):
                config = MultimodalConfig(model, kv_cache_quantization="kivi", kv_cache_bits=bits)
                self.assertEqual(config.kv_cache_bits, bits)

    def test_reject_text_awq_and_changed_calibration(self):
        with tempfile.TemporaryDirectory() as directory:
            p = Path(directory)
            (p / "calibration.json").write_text(json.dumps(dict(scope="text")))
            with self.assertRaisesRegex(ValueError, "real image"):
                validate_vl_awq_calibration(p)
            (p / "calibration.json").write_text(
                json.dumps(
                    dict(
                        scope="qwen3_vl_language_decoder_real_images",
                        calibration_file=str(p / "missing"),
                        calibration_sha256="bad",
                    )
                )
            )
            with self.assertRaisesRegex(ValueError, "identity changed"):
                validate_vl_awq_calibration(p)

    def test_patch_linear_is_complete_patch_convolution(self):
        config = Qwen3VLVisionConfig(
            hidden_size=8, patch_size=2, temporal_patch_size=2, in_channels=3
        )
        torch.manual_seed(7)
        layer = GemvPatchEmbed(config).double()
        pixels = torch.randn(7, 24, dtype=torch.float64)
        fast = layer(pixels)
        layer.use_optimized = False
        reference = layer(pixels)
        torch.testing.assert_close(fast, reference, rtol=1e-12, atol=1e-12)
        self.assertEqual(set(layer.state_dict()), {"proj.weight", "proj.bias"})

    def test_metrics_are_explicit_small_subset_proxies(self):
        self.assertEqual(normalize("The TWO cats!"), "2 cats")
        self.assertEqual(
            score(dict(task="text", references=["B"], answer="B"), "B."), dict(option_accuracy=1.0)
        )
        self.assertEqual(
            score(dict(task="caption", references=["a red bus"]), "red bus"),
            dict(caption_token_f1=1.0),
        )
        self.assertEqual(
            score(dict(task="ocr", references=["BUS"] * 10, answer="BUS"), "bus.")[
                "official_accuracy"
            ],
            1.0,
        )


if __name__ == "__main__":
    unittest.main()
