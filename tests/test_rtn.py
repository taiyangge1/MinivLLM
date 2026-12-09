import unittest

import torch

from myvllm.config import normalize_config
from myvllm.layers.linear import QKVColumnParallelLinear
from myvllm.layers.rtn import model_weight_bytes, quantize_model
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight


class RtnTests(unittest.TestCase):
    def test_config_rejects_unsupported_modes(self):
        self.assertIsNone(normalize_config({})["weight_quantization"])
        for changes in (
            {"weight_bits": 2},
            {"weight_bits": True},
            {"weight_group_size": 16},
            {"world_size": 2},
            {"dtype": "bfloat16"},
        ):
            with self.subTest(changes=changes), self.assertRaises(ValueError):
                normalize_config({"weight_quantization": "rtn"} | changes)
        self.assertEqual(
            normalize_config({"weight_quantization": "rtn", "dtype": "float16"})["weight_bits"], 4
        )

    def test_signed_nibbles_ties_zero_and_padding(self):
        # Maximum 7 makes the stored scale exactly 1: ties must round to even.
        weight = torch.tensor([[-7.0, -2.5, -1.5, 0.0, 1.5, 2.5, 7.0]])
        packed, scale = quantize_weight(weight, 32)
        self.assertEqual(scale.item(), 1.0)
        self.assertEqual(packed[0, :4].tolist(), [0x61, 0x86, 0xAA, 0x8F])
        torch.testing.assert_close(
            dequantize_weight(packed, scale, 7, 32),
            torch.tensor([[-7.0, -2.0, -2.0, 0.0, 2.0, 2.0, 7.0]]).half(),
        )
        packed, scale = quantize_weight(torch.zeros(2, 35), 32)
        self.assertTrue(torch.equal(packed, torch.full((2, 32), 0x88, dtype=torch.uint8)))
        self.assertTrue(torch.equal(scale, torch.ones(2, 2).half()))
        self.assertEqual(dequantize_weight(packed, scale, 35, 32).count_nonzero(), 0)

    def test_stored_scales_define_encoding(self):
        torch.manual_seed(731)
        w = torch.randn(3, 137) * 0.037
        for group in (32, 64, 128):
            packed, scales = quantize_weight(w, group)
            # Scalar loop intentionally does not use the vectorized packer or decoder.
            for row in range(3):
                for col in range(137):
                    s = float(scales[row, col // group])
                    q = max(-8, min(7, round(float(w[row, col]) / s)))
                    actual = (int(packed[row, col // 2]) >> (4 * (col % 2))) & 15
                    self.assertEqual(actual, q + 8)
            self.assertEqual(packed.numel() * 2, scales.numel() * group)
        for value in (float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                quantize_weight(torch.full((1, 32), value))

    def test_merged_projection_conversion_releases_dense_weight(self):
        module = QKVColumnParallelLinear(128, 32, 4, 2, bias=True).half()
        for selector, rows in [("q", 128), ("k", 64), ("v", 64)]:
            module.weight_loader(
                module.weight, torch.full((rows, 128), float(rows)).half(), selector
            )
        expected_packed, expected_scale = quantize_weight(module.weight)
        profile = quantize_model(module)
        self.assertEqual(profile["quantized_layers"], 1)
        self.assertIsNone(module.weight)
        self.assertNotIn("weight", module.state_dict())
        self.assertTrue(torch.equal(module.qweight, expected_packed))
        self.assertTrue(torch.equal(module.weight_scales, expected_scale))
        self.assertEqual(model_weight_bytes(module), 256 * 128 // 2 + 256 * 2 + 256 * 2)
        with self.assertRaises(ValueError):
            quantize_model(module)


if __name__ == "__main__":
    unittest.main()
