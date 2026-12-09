"""Independent arithmetic and replay checks for the VL-only MLP policy."""

import unittest

import torch

from myvllm.layers.rtn import linear
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class W4PipelineTests(unittest.TestCase):
    def test_boundaries_stride_bias_and_workspace_fallback(self):
        torch.manual_seed(1939)
        for n, k in [(12288, 2048), (2048, 6144)]:
            packed, scales = quantize_weight(torch.randn(n, k, device="cuda").half() * 0.02)
            dense = dequantize_weight(packed, scales, k)
            bias = torch.randn(n, device="cuda").half() * 0.01
            workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)
            for m in [63, 64, 127, 128, 129, 511, 512]:
                x = (torch.randn(m * 2, k, device="cuda").half() * 0.1)[::2]
                expected = torch.nn.functional.linear(x, dense, bias)
                for scratch in [workspace, workspace[:1]]:
                    actual = linear(
                        x, packed, scales, 128, bias, workspace=scratch, prefill_kernel=True
                    )
                    torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)
            self.assertEqual(linear(x[:0], packed, scales, 128, prefill_kernel=True).shape, (0, n))

    def test_graph_reconstructs_changed_weights_without_dense_shadow(self):
        torch.manual_seed(1939)
        for m, n, k in [(128, 12288, 2048), (128, 2048, 6144), (256, 2048, 6144)]:
            packed, scales = quantize_weight(torch.randn(n, k, device="cuda").half() * 0.02)
            x = torch.randn(m, k, device="cuda").half() * 0.1
            workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)

            def call():
                return linear(x, packed, scales, 128, workspace=workspace, prefill_kernel=True)

            call()
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = call()
            packed.bitwise_xor_(0x11)
            scales.mul_(0.8)
            x.mul_(0.7)
            workspace.fill_(float("nan"))
            graph.replay()
            expected = torch.nn.functional.linear(x, dequantize_weight(packed, scales, k))
            torch.testing.assert_close(out, expected, atol=0.002, rtol=0.003)

    def test_inline_scale_and_other_group_stay_valid(self):
        torch.manual_seed(7)
        for group in [32, 128]:
            n, k, m = 2048, 6144, 64
            packed, scales = quantize_weight(torch.randn(n, k, device="cuda").half() * 0.02, group)
            x = torch.randn(m, k, device="cuda").half() * 0.1
            inverse = torch.exp(torch.linspace(-1, 1, k, device="cuda")).half()
            actual = linear(x, packed, scales, group, input_scales=inverse, prefill_kernel=True)
            expected = torch.nn.functional.linear(
                (x.float() * inverse.float()).half(), dequantize_weight(packed, scales, k, group)
            )
            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)


if __name__ == "__main__":
    unittest.main()
