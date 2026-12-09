"""Independent eager FP16 reference for shared/fused multimodal rotation."""

import unittest

import torch

from myvllm.layers.rotary_embedding import apply_rotary_pos_emb
from myvllm.multimodal.model import InterleavedMRoPE


class SharedRotaryTests(unittest.TestCase):
    def test_shared_tables_match_position_interface(self):
        rotary = InterleavedMRoPE(128, 5000000, [24, 20, 20])
        positions = torch.tensor([[0, 7, 7, 10], [0, 9, 13, 10], [0, 8, 15, 10]])
        q, k = torch.randn(4, 16, 128).half(), torch.randn(4, 8, 128).half()
        expected = rotary(positions, q, k)
        actual = rotary(rotary.tables(positions, q.dtype), q, k)
        for a, b in zip(actual, expected):
            torch.testing.assert_close(a, b, atol=0, rtol=0)

    @unittest.skipUnless(torch.cuda.is_available(), "CUDA required")
    def test_fused_matches_eager_bitwise_and_updates_positions(self):
        from myvllm.multimodal.rotary import rotate

        torch.manual_seed(939)
        rotary = InterleavedMRoPE(128, 5000000, [24, 20, 20]).cuda()
        for tokens in (1, 2, 17, 128, 256):
            for strided in (False, True):
                with self.subTest(tokens=tokens, strided=strided):
                    q = torch.randn(tokens, 16, 256, device="cuda").half()
                    k = torch.randn(tokens, 8, 256, device="cuda").half()
                    q, k = (q[..., ::2], k[..., ::2]) if strided else (q[..., :128], k[..., :128])
                    for offset in (0, 4096):
                        positions = torch.arange(tokens, device="cuda").expand(3, -1) + offset
                        cos, sin = rotary.tables(positions, q.dtype)
                        expected = (
                            apply_rotary_pos_emb(q, cos, sin),
                            apply_rotary_pos_emb(k, cos, sin),
                        )
                        actual = rotate(q, k, cos, sin)
                        for a, b in zip(actual, expected):
                            self.assertTrue(torch.equal(a, b))


if __name__ == "__main__":
    unittest.main()
