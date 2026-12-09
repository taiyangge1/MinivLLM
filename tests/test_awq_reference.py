"""Independent checks for quality-only upstream adaptation."""

import unittest

import torch

from benchmarks.compare_awq_reference import official_functions
from myvllm.layers.awq import reconstructed


class ReferenceAwqTests(unittest.TestCase):
    def test_symmetric_matches_existing_encoding(self):
        env, _ = official_functions(True)
        torch.manual_seed(32)
        w = torch.randn(16, 256).half()
        self.assertTrue(
            torch.equal(
                env["pseudo_quantize_tensor"](w, n_bit=4, q_group_size=128), reconstructed(w, 128)
            )
        )

    def test_upstream_asymmetric_matches_independent_group_formula(self):
        env, _ = official_functions(False)
        torch.manual_seed(32)
        w = torch.randn(16, 256).half()
        w[0] = 0
        w[1] += 1.5
        grouped = w.reshape(-1, 128)
        lo, hi = grouped.amin(-1, keepdim=True), grouped.amax(-1, keepdim=True)
        scale = (hi - lo).clamp_min(1e-5) / 15
        zero = (-torch.round(lo / scale)).clamp(0, 15)
        expected = ((torch.round(grouped / scale) + zero).clamp(0, 15) - zero) * scale
        actual = env["pseudo_quantize_tensor"](w, n_bit=4, q_group_size=128)
        self.assertTrue(torch.equal(actual, expected.reshape_as(w)))
        self.assertTrue(torch.isfinite(actual).all())

    def test_upstream_scale_helpers_preserve_function_without_quantization(self):
        # CPU implementation of .cuda() is unnecessary: helpers operate where
        # the tensors are. Use float32 to isolate algebra from FP16 rounding.
        env, _ = official_functions(False)
        torch.manual_seed(32)
        norm = torch.nn.LayerNorm(128)
        first = torch.nn.Linear(128, 256)
        second = torch.nn.Linear(256, 128)
        x = torch.randn(8, 128)
        reference = first(norm(x))
        env["scale_ln_fcs"](norm, [first], torch.linspace(0.5, 2.0, 128))
        torch.testing.assert_close(first(norm(x)), reference)
        reference = second(first(norm(x)))
        env["scale_fc_fc"](first, second, torch.linspace(0.5, 2.0, 256))
        torch.testing.assert_close(second(first(norm(x))), reference)
