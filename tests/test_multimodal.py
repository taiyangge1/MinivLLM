"""CPU multimodal geometry and processor contract; no model download."""

import importlib.util
import os
import tempfile
import types
import unittest

if importlib.util.find_spec("PIL") is None or importlib.util.find_spec("torchvision") is None:
    raise unittest.SkipTest("Install the multimodal extra")

import torch
from PIL import Image
from transformers import Qwen3VLTextConfig
from transformers.models.qwen3_vl.modeling_qwen3_vl import (
    Qwen3VLModel,
    Qwen3VLTextRotaryEmbedding,
    apply_rotary_pos_emb,
)

from myvllm.multimodal.config import MultimodalConfig
from myvllm.multimodal.inputs import (
    MultimodalRequest,
    image_positions,
    load_processor,
    processor_inputs,
)
from myvllm.multimodal.model import InterleavedMRoPE


class MultimodalGeometryTests(unittest.TestCase):
    def test_positions_match_independent_hf_rectangular_and_text(self):
        config = types.SimpleNamespace(
            image_token_id=10,
            video_token_id=11,
            vision_start_token_id=9,
            vision_config=types.SimpleNamespace(spatial_merge_size=2),
        )
        for h, w in ((2, 2), (14, 20), (28, 8), (8, 28)):
            count = h * w // 4
            ids = torch.tensor([[1, 2, 9] + [10] * count + [12, 3, 4]])
            grid = torch.tensor([[1, h, w]])
            expected, delta = Qwen3VLModel.get_rope_index(
                types.SimpleNamespace(config=config), ids, image_grid_thw=grid
            )
            actual, actual_delta = image_positions(
                ids[0], grid, image_token_id=10, vision_start_token_id=9, merge_size=2
            )
            torch.testing.assert_close(actual, expected[:, 0], atol=0, rtol=0)
            self.assertEqual(actual_delta, delta.item())
            # First decode position must follow the maximum mRoPE position,
            # while its physical KV slot is the original expanded prompt length.
            self.assertEqual(len(ids[0]) + actual_delta, actual.max().item() + 1)
        ids = torch.tensor([1, 2, 3])
        pos, delta = image_positions(
            ids, None, image_token_id=10, vision_start_token_id=9, merge_size=2
        )
        torch.testing.assert_close(pos, ids.sub(1).expand(3, -1))
        self.assertEqual(delta, 0)

    def test_interleaved_rotation_matches_hf(self):
        torch.manual_seed(42)
        c = Qwen3VLTextConfig(
            hidden_size=256,
            head_dim=128,
            num_attention_heads=2,
            num_key_value_heads=1,
            rope_theta=5000000,
            rope_scaling=dict(
                rope_type="default", mrope_interleaved=True, mrope_section=[24, 20, 20]
            ),
        )
        ref = Qwen3VLTextRotaryEmbedding(c)
        actual = InterleavedMRoPE(128, 5000000, [24, 20, 20])
        positions = torch.tensor([[0, 7, 7, 10], [0, 9, 13, 10], [0, 8, 15, 10]])
        q, k = torch.randn(4, 2, 128).half(), torch.randn(4, 1, 128).half()
        cos, sin = ref(q, positions[:, None])
        eq, ek = apply_rotary_pos_emb(q.transpose(0, 1)[None], k.transpose(0, 1)[None], cos, sin)
        aq, ak = actual(positions, q, k)
        torch.testing.assert_close(aq, eq[0].transpose(0, 1), atol=0, rtol=0)
        torch.testing.assert_close(ak, ek[0].transpose(0, 1), atol=0, rtol=0)

    def test_invalid_multimodal_contracts_fail_early(self):
        for ids, grid in [
            ([9, 10], None),
            ([9, 10], [[1, 4, 4]]),
            ([9, 10], [[2, 2, 2]]),
            ([9, 10], [[1, 3, 2]]),
        ]:
            with self.assertRaises(ValueError):
                image_positions(ids, grid, image_token_id=10, vision_start_token_id=9, merge_size=2)
        with self.assertRaises(ValueError):
            MultimodalRequest("question", ["a.png", "b.png"])
        with tempfile.TemporaryDirectory() as model:
            for changes in [
                dict(dtype="bfloat16"),
                dict(block_size=30),
                dict(max_image_pixels=1000000),
                dict(max_model_length=True),
            ]:
                with self.assertRaises(ValueError):
                    MultimodalConfig(model, **changes)

    @unittest.skipUnless(os.getenv("MINIVLLM_VLM_MODEL"), "Local processor required")
    def test_fast_processor_respects_explicit_area_budget(self):
        p = load_processor(os.environ["MINIVLLM_VLM_MODEL"], max_pixels=128 * 128)
        for size in ((1600, 800), (800, 1600)):
            x = processor_inputs(p, MultimodalRequest("Describe.", Image.new("RGB", size)))
            grid = x["image_grid_thw"][0]
            self.assertLessEqual(grid[1:].prod().item() * 16**2, 128 * 128)
            self.assertEqual(
                (x["input_ids"] == p.image_token_id).sum().item(), grid.prod().item() // 4
            )
