"""Check split-K and shared prefill storage against independent dense weights."""

import unittest

import torch

from myvllm.layers.awq_asymmetric_reference import (
    dequantize_weight as asymmetric_dense,
)
from myvllm.layers.awq_asymmetric_reference import (
    quantize_weight as asymmetric_quantize,
)
from myvllm.layers.rtn import linear
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight


def pack(weight, asymmetric):
    if asymmetric:
        return asymmetric_quantize(weight)
    p, s = quantize_weight(weight)
    return p, s, None


def dense(p, s, z, k):
    return asymmetric_dense(p, s, z, k) if z is not None else dequantize_weight(p, s, k)


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class AwqWorkspaceTests(unittest.TestCase):
    def test_split_prefill_boundaries_tails_stride_bias_and_fallback(self):
        torch.manual_seed(939)
        for asymmetric in (False, True):
            for n, k in ((2048, 2048), (2053, 2051), (2048, 6144)):
                p, s, z = pack(torch.randn(n, k, device="cuda").half() * 0.03, asymmetric)
                weight = dense(p, s, z, k)
                workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)
                inverse = torch.exp(torch.linspace(-2, 2, k, device="cuda")).half()
                bias = torch.randn(n, device="cuda").half() * 0.01
                for m in (1, 3, 4, 8, 511, 512, 513):
                    x = (torch.randn(m * 2, k, device="cuda").half() * 0.1)[::2]
                    for inv in (None, inverse):
                        with self.subTest(
                            asymmetric=asymmetric, n=n, k=k, m=m, inline=inv is not None
                        ):
                            scaled = (x.float() * inv.float()).half() if inv is not None else x
                            expected = torch.nn.functional.linear(scaled, weight, bias)
                            actual = linear(x, p, s, 128, bias, inv, z, workspace, 4)
                            torch.testing.assert_close(actual, expected, atol=0.002, rtol=0.003)
                # A small scratch buffer must fall back, not write out of bounds.
                torch.testing.assert_close(
                    linear(x, p, s, 128, bias, inverse, z, workspace[:1], 4),
                    expected,
                    atol=0.002,
                    rtol=0.003,
                )
                with self.assertRaises(ValueError):
                    linear(x, p, s, 128, zero_points=z, workspace=workspace.float())

    def test_graph_dynamic_weights_and_two_layers_share_storage(self):
        torch.manual_seed(939)
        n = k = 2048
        for asymmetric in (False, True):
            p, s, z = pack(torch.randn(n, k, device="cuda").half() * 0.03, asymmetric)
            p2, s2, z2 = pack(torch.randn(n, k, device="cuda").half() * 0.03, asymmetric)
            workspace = torch.empty(n * k, device="cuda", dtype=torch.float16)
            inv = torch.ones(k, device="cuda", dtype=torch.float16)
            for m in (4, 8, 512):
                x = torch.randn(m, k, device="cuda").half() * 0.1
                inverse = inv if m == 512 else None

                def forward():
                    a = linear(
                        x,
                        p,
                        s,
                        128,
                        input_scales=inverse,
                        zero_points=z,
                        workspace=workspace,
                        split_k=4,
                    )
                    b = linear(a, p2, s2, 128, zero_points=z2, workspace=workspace, split_k=4)
                    return a, b

                forward()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph):
                    a, b = forward()
                snapshot_a, snapshot_b = a.clone(), b.clone()
                workspace.fill_(float("nan"))
                torch.testing.assert_close(a, snapshot_a, atol=0, rtol=0)
                torch.testing.assert_close(b, snapshot_b, atol=0, rtol=0)
                p.bitwise_xor_(0x11)
                p2.bitwise_xor_(0x11)
                if z is not None:
                    z.bitwise_xor_(0x11)
                    z2.bitwise_xor_(0x11)
                s.mul_(0.9)
                s2.mul_(0.9)
                inv.mul_(0.9)
                x.mul_(0.7)
                graph.replay()
                scaled = (x.float() * inverse.float()).half() if inverse is not None else x
                expected_a = torch.nn.functional.linear(scaled, dense(p, s, z, k))
                expected_b = torch.nn.functional.linear(expected_a, dense(p2, s2, z2, k))
                torch.testing.assert_close(a, expected_a, atol=0.002, rtol=0.003)
                torch.testing.assert_close(b, expected_b, atol=0.002, rtol=0.003)


if __name__ == "__main__":
    unittest.main()
