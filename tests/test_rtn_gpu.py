import unittest

import torch

from myvllm.layers.linear import ColumnParallelLinear, RowParallelLinear
from myvllm.layers.rtn import linear, quantize_model
from myvllm.layers.rtn_reference import dequantize_weight, quantize_weight


@unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
class RtnGpuTests(unittest.TestCase):
    def test_fused_kernels_against_independent_dense_reconstruction(self):
        torch.manual_seed(1739)
        for group in (32, 64, 128):
            # Cover GEMV/GEMM dispatch, odd N/K, row strides and actual projection sizes.
            for m, n, k in [
                (1, 35, 137),
                (2, 37, 128),
                (3, 67, 256),
                (4, 67, 256),
                (7, 65, 137),
                (8, 37, 128),
                (9, 65, 130),
                (33, 71, 257),
                (128, 256, 1024),
                (4, 1024, 3072),
                (4, 2048, 5632),
            ]:
                with self.subTest(group=group, shape=(m, n, k)):
                    x = torch.randn(m * 2, k, device="cuda", dtype=torch.float16).mul_(0.1)[::2]
                    self.assertEqual(x.stride(0), 2 * k)
                    w = torch.randn(n, k, device="cuda", dtype=torch.float16) * 0.03
                    bias = torch.randn(n, device="cuda", dtype=torch.float16) * 0.01
                    packed, scales = quantize_weight(w, group)
                    dense = dequantize_weight(packed, scales, k, group)
                    ref = torch.nn.functional.linear(x, dense, bias)
                    out = linear(x, packed, scales, group, bias)
                    torch.testing.assert_close(out, ref, atol=0.002, rtol=0.003)
                    no_bias = linear(x, packed, scales, group)
                    torch.testing.assert_close(
                        no_bias, torch.nn.functional.linear(x, dense), atol=0.002, rtol=0.003
                    )

    def test_zero_groups_and_graph_replay_changed_inputs(self):
        torch.manual_seed(7)
        for m in (1, 2, 3, 7, 8, 9, 128):
            x = torch.randn(m, 256, device="cuda", dtype=torch.float16)
            w = torch.randn(65, 256, device="cuda", dtype=torch.float16) * 0.03
            w[0] = 0
            w[1, :128] = 0
            packed, scale = quantize_weight(w)
            dense = dequantize_weight(packed, scale, 256)
            for _ in range(2):
                linear(x, packed, scale, 128)
            torch.cuda.synchronize()
            graph = torch.cuda.CUDAGraph()
            with torch.cuda.graph(graph):
                out = linear(x, packed, scale, 128)
            for value in (0.0, 0.2, -0.15):
                x.fill_(value)
                graph.replay()
                torch.testing.assert_close(
                    out, torch.nn.functional.linear(x, dense), atol=0.002, rtol=0.003
                )
                self.assertEqual(out[0, 0].item(), 0.0)
            self.assertEqual(linear(x[:0], packed, scale, 128).shape, (0, 65))

    def test_invalid_layout_is_rejected_before_launch(self):
        x = torch.zeros(1, 128, device="cuda", dtype=torch.float16)
        p, s = quantize_weight(torch.zeros(5, 128, device="cuda", dtype=torch.float16))
        for packed, scale in ((p[:, :-1], s), (p, s[:, :0]), (p.int(), s), (p, s.float())):
            with self.assertRaises(ValueError):
                linear(x, packed, scale, 128)
        with self.assertRaises(ValueError):
            linear(x.float(), p, s, 128)
        with self.assertRaises(ValueError):
            linear(x, p, s, 128, torch.zeros(10, device="cuda", dtype=torch.float16)[::2])

    def test_projection_bias_and_actual_memory(self):
        for cls in (ColumnParallelLinear, RowParallelLinear):
            layer = cls(128, 65, bias=True).cuda().half()
            torch.nn.init.normal_(layer.weight, std=0.03)
            torch.nn.init.normal_(layer.bias, std=0.01)
            packed, scales = quantize_weight(layer.weight)
            dense = dequantize_weight(packed, scales, 128)
            quantize_model(layer)
            x = torch.randn(4, 128, device="cuda", dtype=torch.float16)
            torch.testing.assert_close(
                layer(x), torch.nn.functional.linear(x, dense, layer.bias), atol=0.002, rtol=0.003
            )
            self.assertEqual([n for n, _ in layer.named_parameters()], ["bias"])


if __name__ == "__main__":
    unittest.main()
