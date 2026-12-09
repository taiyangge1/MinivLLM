"""Content identity, byte ownership and eviction independent of a CUDA model."""

import importlib.util
import unittest

if importlib.util.find_spec("PIL") is None:
    raise unittest.SkipTest("Install the multimodal extra")

import torch

from myvllm.multimodal.cache import VisionFeatureCache, feature_key


class VisionCacheTests(unittest.TestCase):
    def test_identity_uses_pixels_grid_and_model_processor_namespace(self):
        inputs = dict(
            pixel_values=torch.arange(12).float().reshape(3, 4),
            image_grid_thw=torch.tensor([[1, 2, 2]]),
        )
        key = feature_key(inputs, "model-A:processor-1:fp16")
        self.assertEqual(
            key, feature_key({k: v.clone() for k, v in inputs.items()}, "model-A:processor-1:fp16")
        )
        self.assertNotEqual(key, feature_key(inputs, "model-B:processor-1:fp16"))
        for name in inputs:
            changed = {k: v.clone() for k, v in inputs.items()}
            changed[name].flatten()[0] += 1
            self.assertNotEqual(key, feature_key(changed, "model-A:processor-1:fp16"))

    def test_byte_bound_lru_owned_views_and_active_pins(self):
        c = VisionFeatureCache(32, 2)
        source = torch.arange(100).float()
        a = c.put("a", (source[:4],))
        self.assertEqual(a[0].untyped_storage().nbytes(), 16)
        source.zero_()
        self.assertEqual(a[0].tolist(), [0, 1, 2, 3])
        c.put("b", (torch.ones(4),))
        self.assertIs(c.get("a"), a)
        c.put("c", (torch.ones(4) * 2,))
        self.assertIsNone(c.get("b"))
        self.assertEqual(c.stats()["evictions"], 1)
        self.assertLessEqual(c.stats()["bytes"], 32)
        c.clear()
        self.assertEqual(c.stats()["bytes"], 0)
        self.assertEqual(a[0].tolist(), [0, 1, 2, 3])

    def test_oversized_and_disabled_entries_do_not_retire_useful_cache(self):
        c = VisionFeatureCache(16, 1)
        c.put("a", (torch.ones(4),))
        large = (torch.ones(8),)
        self.assertIs(c.put("large", large), large)
        self.assertEqual(c.stats()["oversized"], 1)
        self.assertIsNotNone(c.get("a"))
        d = VisionFeatureCache(0, 1)
        self.assertIs(d.put("x", large), large)
        self.assertIsNone(d.get("x"))
        self.assertEqual(d.stats()["bytes"], 0)
