"""VL W4 route boundaries, dense references and dynamic shared scratch."""

import unittest

import torch

from myvllm.layers.rtn import linear
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class VlPrefillTests(unittest.TestCase):
    def test_boundaries_stride_bias_and_bounded_workspace(self):
        torch.manual_seed(939)
        for n, k, inline in [(4096, 2048, False), (2048, 2048, True), (2048, 6144, False)]:
            p, s = quantize_weight(torch.randn(n, k, device="cuda").half() * 0.02)
            dense = dequantize_weight(p, s, k)
            workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)
            inverse = torch.exp(torch.linspace(-1, 1, k, device="cuda")).half() if inline else None
            bias = torch.randn(n, device="cuda").half() * 0.01
            for m in (64, 127, 128, 129, 255, 256, 257, 512):
                x = (torch.randn(m * 2, k, device="cuda").half() * 0.1)[::2]
                scaled = x if inverse is None else (x.float() * inverse.float()).half()
                expected = torch.nn.functional.linear(scaled, dense, bias)
                actual = linear(x, p, s, 128, bias, inverse, workspace=workspace, vl_prefill=True)
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)
                # Bounded scratch exhaustion takes the fused fallback.
                actual = linear(
                    x, p, s, 128, bias, inverse, workspace=workspace[:1], vl_prefill=True
                )
                torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)

    def test_graph_reflects_changed_weights_and_scales(self):
        torch.manual_seed(939)
        m = n = k = 2048
        m = 128
        p, s = quantize_weight(torch.randn(n, k, device="cuda").half() * 0.02)
        x = torch.randn(m, k, device="cuda").half() * 0.1
        inv = torch.ones(k, device="cuda", dtype=torch.float16)
        workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)

        def forward():
            return linear(x, p, s, 128, input_scales=inv, workspace=workspace, vl_prefill=True)

        forward()
        torch.cuda.synchronize()
        graph = torch.cuda.CUDAGraph()
        with torch.cuda.graph(graph):
            out = forward()
        before = out.clone()
        workspace.fill_(float("nan"))
        torch.testing.assert_close(out, before, atol=0, rtol=0)
        p.bitwise_xor_(0x11)
        s.mul_(0.9)
        inv.mul_(0.8)
        x.mul_(0.7)
        graph.replay()
        expected = torch.nn.functional.linear(
            (x.float() * inv.float()).half(), dequantize_weight(p, s, k)
        )
        torch.testing.assert_close(out, expected, atol=0.002, rtol=0.003)


if __name__ == "__main__":
    unittest.main()
