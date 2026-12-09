import json
import tempfile
import unittest
from pathlib import Path

import torch
from safetensors.torch import save_file

from benchmarks.compare_awq_reference import official_functions
from myvllm.layers.awq import load_quantized_model, sha256
from myvllm.layers.awq_asymmetric_reference import FORMAT, dequantize_weight, quantize_weight
from myvllm.layers.linear import ReplicatedLinear
from myvllm.layers.rtn import model_weight_bytes
from myvllm.utils.experiment import model_identity


class AsymmetricTests(unittest.TestCase):
    def test_encoding_matches_frozen_fp16_quantizer_and_edge_groups(self):
        torch.manual_seed(939)
        _, upstream = official_functions(False)
        for group in (32, 64, 128):
            w = torch.randn(7, group * 3).half() * 0.03
            w[0] = 0
            w[1] = 0.1
            w[2] = -0.1
            w[3] += 1
            packed, scale, zp = quantize_weight(w, group)
            actual = dequantize_weight(packed, scale, zp, w.shape[1], group)
            expected = upstream(w, n_bit=4, zero_point=True, q_group_size=group)
            self.assertTrue(torch.equal(actual, expected))
            self.assertEqual(zp.shape, (7, 2))
            self.assertTrue((zp[:, -1] >> 4 == 0).all())
        for k in (1, 31, 33, 137):
            w = torch.randn(3, k).half() * 0.03
            p, s, z = quantize_weight(w, 32)
            self.assertEqual(dequantize_weight(p, s, z, k, 32).shape, w.shape)
        with self.assertRaises(ValueError):
            quantize_weight(torch.tensor([[float("nan")]]).half())
        with self.assertRaises(ValueError):
            quantize_weight(torch.tensor([[-65504.0, 65504.0]]).half())

    def test_nibble_order_independent_hand_encoding(self):
        # Three 32-channel groups, odd group count. Low input/group nibble first.
        p = torch.full((1, 48), 0xA3, dtype=torch.uint8)
        s = torch.tensor([[0.5, 0.25, 1.0]], dtype=torch.float16)
        z = torch.tensor([[0x72, 0x0F]], dtype=torch.uint8)
        result = dequantize_weight(p, s, z, 96, 32)
        codes = torch.tensor([3.0, 10.0] * 48).reshape(1, 3, 32)
        expected = (
            ((codes - torch.tensor([2.0, 7.0, 15.0])[None, :, None]) * s.float()[:, :, None])
            .reshape(1, 96)
            .half()
        )
        self.assertTrue(torch.equal(result, expected))

    def test_loader_validation_atomicity_and_zero_storage_accounting(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp)
            original = path / "model"
            original.mkdir()
            model = torch.nn.ModuleDict({"linear": ReplicatedLinear(96, 8, False).half()})
            torch.nn.init.normal_(model["linear"].weight, std=0.03)
            p, s, z = quantize_weight(model["linear"].weight, 32)
            tensors = {
                "linear.qweight": p,
                "linear.weight_scales": s,
                "linear.weight_zero_points": z,
                "linear.input_scales": torch.ones(96).half(),
            }
            manifest = dict(
                format=FORMAT, zero_point=True, group_size=32, model=model_identity(original)
            )

            def write():
                save_file(tensors, str(path / "weights.safetensors"))
                manifest["artifact_sha256"] = sha256(path / "weights.safetensors")
                (path / "calibration.json").write_text(json.dumps(manifest))

            tensors["linear.weight_zero_points"] = z[:, :1].contiguous()
            write()
            with self.assertRaises(ValueError):
                load_quantized_model(model, path, original, 32)
            self.assertIsNotNone(model["linear"].weight)
            tensors["linear.weight_zero_points"] = z
            write()
            profile = load_quantized_model(model, path, original, 32)
            self.assertEqual(profile["zero_point_bytes"], z.numel())
            self.assertEqual(model_weight_bytes(model), p.numel() + s.numel() * 2 + z.numel() + 192)
            self.assertFalse(profile["dense_weight_shadow"])
