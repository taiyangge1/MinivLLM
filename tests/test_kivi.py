import unittest

import torch

from myvllm.config import normalize_config
from myvllm.engine.kivi_pages import KiviPagePlanner
from myvllm.layers.kivi_reference import dequantize_pages, quantize_pages


class KiviReferenceTests(unittest.TestCase):
    def test_packing_constants_axes_and_error_bound(self):
        torch.manual_seed(71)
        x = torch.randn(2, 32, 2, 64)
        for bits in (2, 4):
            for key in (False, True):
                with self.subTest(bits=bits, key=key):
                    packed, scale, lower = quantize_pages(x, bits, 16, key=key)
                    rebuilt = dequantize_pages(packed, scale, lower, bits, 16, key=key)
                    self.assertEqual(packed.shape[-1], 64 * bits // 8)
                    expanded = (
                        scale[:, :, None].expand(2, 2, 16, 2, 64).reshape(x.shape)
                        if key
                        else scale[..., None].expand(2, 32, 2, 4, 16).reshape(x.shape)
                    )
                    self.assertTrue(((rebuilt - x).abs() <= expanded / 2 + 1e-6).all())
                    constant = torch.full_like(x, -3.125)
                    p, s, z = quantize_pages(constant, bits, 16, key=key)
                    self.assertEqual(p.count_nonzero().item(), 0)
                    self.assertTrue(
                        torch.equal(dequantize_pages(p, s, z, bits, 16, key=key), constant)
                    )
        # Known affine levels exercise every code and the low-to-high packing order.
        ramp = torch.arange(16).float()[None, None, None].expand(1, 16, 1, 16)
        packed, _, _ = quantize_pages(ramp, 4, 16, key=False)
        self.assertEqual(packed[0, 0, 0].tolist(), [16, 50, 84, 118, 152, 186, 220, 254])

    def test_config_rejects_cross_page_groups_and_invalid_precision(self):
        good = dict(kv_cache_quantization="kivi", block_size=32)
        self.assertEqual(normalize_config(good)["kv_cache_bits"], 4)
        for patch in (
            dict(kv_cache_bits=8),
            dict(kv_cache_bits=True),
            dict(kv_cache_bits=4.0),
            dict(block_size=16),
            dict(kv_cache_group_size=7),
            dict(kv_cache_residual_tokens=33),
        ):
            with self.subTest(patch=patch), self.assertRaises(ValueError):
                normalize_config(good | patch)

    def test_planner_shared_pages_reuse_and_bounded_staging(self):
        planner = KiviPagePlanner(8, 3, 16)
        planner.prepare([(3, 0, 16), (1, 0, 16), (6, 0, 3)], {3, 1, 6})
        self.assertEqual(planner.compression_candidates({1, 6}), [3])
        planner.commit_compression([3])
        self.assertEqual(planner.mapping[3], -1)
        planner.prepare([(6, 3, 5), (4, 0, 16)], {3, 6, 4})
        self.assertEqual(planner.mapping[1], -1)  # freed / preempted
        with self.assertRaises(RuntimeError):
            planner.prepare([(3, 5, 6)], {3, 6, 4})
        planner.prepare([(3, 0, 2)], {3, 4})  # recycled physical ID resets owner
        self.assertEqual(planner.counts[3], 2)
        self.assertEqual(len(set(s for s in planner.mapping if s >= 0)), 2)
        self.assertEqual(len(planner.free), 1)

    def test_fp16_parameters_round_before_encoding_and_guard_small_ranges(self):
        x = torch.randn(2, 32, 2, 64)
        x[0, :, 0, 0] = torch.linspace(0, 2e-7, 32)
        for key in (True, False):
            for bits in (2, 4):
                p, s, z = quantize_pages(x, bits, 32, key=key, metadata_dtype=torch.float16)
                self.assertEqual(s.dtype, torch.float16)
                self.assertTrue((s > 0).all())
                reconstructed = dequantize_pages(p, s, z, bits, 32, key=key)
                self.assertTrue(torch.isfinite(reconstructed).all())
                if key:
                    self.assertEqual(s[0, 0, 0, 0].item(), 2**-24)

    def test_direct_planner_reuses_retiring_slots_without_chunk_reservation(self):
        from myvllm.engine.kivi_pages import DirectKiviPagePlanner

        planner = DirectKiviPagePlanner(6, 2, 32)
        old, post, pages = planner.plan([(3, 0, 32), (0, 0, 32), (4, 0, 31)], {3, 0, 4}, {0, 4})
        self.assertEqual(pages, [3])
        planner.commit()
        self.assertEqual(len(planner.free), 0)
        old, post, pages = planner.plan([(4, 31, 32), (1, 0, 32), (2, 0, 32)], {3, 0, 4, 1, 2}, {2})
        self.assertEqual(pages, [0, 1, 4])
        self.assertGreaterEqual(old[4], 0)
        self.assertEqual(post[4], -1)
        self.assertGreaterEqual(post[2], 0)
        planner.commit()
        self.assertEqual(len(planner.free), 1)


if __name__ == "__main__":
    unittest.main()
