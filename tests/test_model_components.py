"""Independent small mathematical checks for checkpoint loading and model primitives."""

import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

import torch
from safetensors.torch import save_file

from myvllm.layers.layernorm import RMSNorm
from myvllm.layers.linear import ColumnParallelLinear, QKVColumnParallelLinear, RowParallelLinear
from myvllm.layers.rotary_embedding import RotaryEmbedding
from myvllm.utils.loader import load_weights_from_checkpoint


class ModelComponentTests(unittest.TestCase):
    def test_tp_shards_reconstruct_dense_projection_and_bias_is_added_once(self):
        torch.manual_seed(19)
        x = torch.randn(3, 8)
        weight, bias = torch.randn(6, 8), torch.randn(6)
        columns, rows = [], []
        with (
            patch("torch.distributed.is_initialized", return_value=True),
            patch("torch.distributed.get_world_size", return_value=2),
        ):
            for rank in range(2):
                with patch("torch.distributed.get_rank", return_value=rank):
                    column = ColumnParallelLinear(8, 6)
                    column.weight_loader(column.weight, weight)
                    column.weight_loader(column.bias, bias)
                    columns.append(column(x))
                    row = RowParallelLinear(8, 6)
                    row.weight_loader(row.weight, weight)
                    row.weight_loader(row.bias, bias)
                    # Identity collective lets the test sum independent rank contributions.
                    with patch("torch.distributed.all_reduce"):
                        rows.append(row(x[:, rank * 4 : (rank + 1) * 4]) - bias)
        reference = torch.nn.functional.linear(x, weight, bias)
        torch.testing.assert_close(torch.cat(columns, -1), reference)
        torch.testing.assert_close(sum(rows) + bias, reference)

    def test_packed_qkv_checkpoint_requires_every_piece(self):
        class Model(torch.nn.Module):
            def __init__(self):
                super().__init__()
                self.attn = torch.nn.Module()
                self.attn.qkv_projection = QKVColumnParallelLinear(8, 4, 2, 1)

        weights = {
            "attn.q_proj.weight": torch.randn(8, 8),
            "attn.k_proj.weight": torch.randn(4, 8),
            "attn.v_proj.weight": torch.randn(4, 8),
        }
        with tempfile.TemporaryDirectory() as directory:
            path = Path(directory) / "model.safetensors"
            save_file(weights, path)
            model = Model()
            load_weights_from_checkpoint(model, directory)
            torch.testing.assert_close(
                model.attn.qkv_projection.weight, torch.cat(list(weights.values()), 0)
            )
            save_file({k: v for k, v in weights.items() if "v_proj" not in k}, path)
            with self.assertRaisesRegex(ValueError, "Incomplete packed"):
                load_weights_from_checkpoint(Model(), directory)

    def test_rope_at_long_positions_matches_independent_transformers_rotation(self):
        from transformers.models.llama.modeling_llama import apply_rotary_pos_emb

        torch.manual_seed(23)
        positions = torch.tensor([0, 15, 16, 1023, 2047])
        rope = RotaryEmbedding(10000, 64, 2048)
        inverse = 1.0 / (10000 ** (torch.arange(0, 64, 2, dtype=torch.float32) / 64))
        angles = positions.float()[:, None] * inverse
        frequencies = torch.cat([angles, angles], -1)
        for dtype in (torch.float32, torch.float16, torch.bfloat16):
            with self.subTest(dtype=dtype):
                q, k = torch.randn(5, 4, 64).to(dtype), torch.randn(5, 2, 64).to(dtype)
                # Primitive math test; CUDA integration covers compiled execution.
                actual_q, actual_k = rope.forward.__wrapped__(rope, positions, q, k)
                expected_q, expected_k = apply_rotary_pos_emb(
                    q, k, frequencies.cos().to(dtype), frequencies.sin().to(dtype), unsqueeze_dim=1
                )
                torch.testing.assert_close(actual_q, expected_q)
                torch.testing.assert_close(actual_k, expected_k)

    def test_rmsnorm_fp16_avoids_square_overflow_and_retains_residual(self):
        x = torch.tensor([[300.0, -400.0, 500.0, 200.0]], dtype=torch.float16)
        residual = torch.tensor([[10.0, 20.0, -10.0, 30.0]], dtype=torch.float16)
        gamma = torch.tensor([1.0, 2.0, 0.5, 1.5], dtype=torch.float16)
        layer = RMSNorm(gamma)
        layer.rms_forward = lambda values: RMSNorm.rms_forward.__wrapped__(layer, values)
        actual, committed = layer(x, residual)
        combined = (x + residual).float()
        expected = combined / torch.sqrt(combined.square().mean(-1, keepdim=True) + 1e-5)
        expected = expected.to(x.dtype) * gamma
        self.assertTrue(torch.isfinite(actual).all())
        torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(committed, x + residual)


if __name__ == "__main__":
    unittest.main()
