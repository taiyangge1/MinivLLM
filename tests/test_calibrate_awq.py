import unittest
from unittest.mock import patch

import torch

from myvllm.layers import awq
from myvllm.layers.awq_asymmetric_reference import dequantize_weight, quantize_weight
from scripts import calibrate_awq


class CalibrationQuantizerTests(unittest.TestCase):
    def test_asymmetric_search_and_clip_use_export_quantizer(self):
        torch.manual_seed(939)
        weight = (torch.rand(8, 64) * 0.12 - 0.03).half()
        x = (torch.randn(16, 64) * 0.1).half()
        original = awq.reconstructed

        def check(*args):
            self.assertIsNot(awq.reconstructed, original)
            candidate, inverse, stats = awq.search_scale(weight, x, group=32, grid=3)
            packed, scales, zeros = quantize_weight(candidate, 32)
            dense = dequantize_weight(packed, scales, zeros, 64, 32)
            output = torch.nn.functional.linear(awq.scaled_input(x, inverse), dense).float()
            reference = torch.nn.functional.linear(x, weight).float()
            self.assertAlmostEqual((output - reference).square().mean().item(), stats["scale_mse"])
            clipped, info = awq.search_clip(
                candidate, awq.scaled_input(x, inverse), group=32, grid=3, batch=4
            )
            p, s, z = quantize_weight(clipped, 32)
            torch.testing.assert_close(
                awq.reconstructed(clipped, 32),
                dequantize_weight(p, s, z, 64, 32),
                atol=0,
                rtol=0,
            )
            clip_x = awq.scaled_input(x, inverse)
            clip_reference = torch.nn.functional.linear(clip_x, candidate).float()
            clip_actual = torch.nn.functional.linear(
                clip_x, dequantize_weight(p, s, z, 64, 32)
            ).float()
            self.assertLessEqual(
                (clip_actual - clip_reference).square().mean().item(), info["before_mse"] + 1e-9
            )
            return "checked"

        with patch.object(calibrate_awq, "_calibrate", side_effect=check):
            self.assertEqual(
                calibrate_awq.calibrate("unused", "unused", asymmetric=True), "checked"
            )
        self.assertIs(awq.reconstructed, original)

    def test_symmetric_and_failure_restore_global_quantizer(self):
        original = awq.reconstructed

        def check(*args):
            self.assertIs(awq.reconstructed, original)

        with patch.object(calibrate_awq, "_calibrate", side_effect=check):
            calibrate_awq.calibrate("unused", "unused")
        with patch.object(
            calibrate_awq, "_calibrate", side_effect=RuntimeError("calibration failed")
        ):
            with self.assertRaisesRegex(RuntimeError, "calibration failed"):
                calibrate_awq.calibrate("unused", "unused", asymmetric=True)
        self.assertIs(awq.reconstructed, original)


if __name__ == "__main__":
    unittest.main()
