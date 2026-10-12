import pickle
import unittest

import torch
from transformers.generation.logits_process import TopKLogitsWarper, TopPLogitsWarper

from myvllm import SamplingParams
from myvllm.engine.sequence import Sequence
from myvllm.layers.sampler import SamplerLayer, filter_logits, request_noise


def sample(logits, seqs):
    sampler = SamplerLayer()
    # Exercise the math without CPU compiler startup; GPU integration uses the
    # compiled production forward and ModelRunner's parameter packing.
    return SamplerLayer.forward.__wrapped__(
        sampler,
        logits,
        torch.tensor([s.temperature for s in seqs]),
        top_k=torch.tensor([s.top_k for s in seqs]),
        top_p=torch.tensor([s.top_p for s in seqs]),
        noise=request_noise(logits, seqs),
        all_greedy=all(s.temperature == 0 for s in seqs),
    )


class SamplingTests(unittest.TestCase):
    def test_validation_and_immutable_parameter_lists(self):
        for values in (
            {"temperature": -1},
            {"temperature": float("nan")},
            {"temperature": True},
            {"top_k": 0},
            {"top_k": True},
            {"top_p": 0},
            {"top_p": 1.1},
            {"seed": -1},
            {"seed": 2**63},
            {"seed": True},
            {"stop": ""},
            {"stop": [1]},
            {"stop_token_ids": [-1]},
            {"stop_token_ids": [True]},
        ):
            with self.assertRaises(ValueError, msg=str(values)):
                SamplingParams(**values)
        stops, ids = ["END"], [20]
        p = SamplingParams(temperature=0, stop=stops, stop_token_ids=ids, seed=0)
        stops.clear()
        ids.clear()
        self.assertEqual(p.stop, ("END",))
        self.assertEqual(p.stop_token_ids, (20,))

    def test_filtering_matches_transformers_including_ties_and_boundary(self):
        logits = torch.tensor([[3.0, 2.0, 2.0, -1.0, -2.0], [0.0, 0.0, 0.0, 0.0, 0.0]])
        original = logits.clone()
        for k in (-1, 1, 3, 100):
            for p in (1.0, 0.9, 0.5, 0.01):
                expected = logits.clone() / 0.7
                if k != -1:
                    expected = TopKLogitsWarper(k)(None, expected)
                expected = TopPLogitsWarper(p)(None, expected)
                actual = filter_logits(
                    logits, torch.tensor([0.7, 0.7]), torch.tensor([k, k]), torch.tensor([p, p])
                )
                torch.testing.assert_close(actual, expected)
        torch.testing.assert_close(logits, original)

    def test_seeded_samples_are_independent_of_order_neighbors_and_global_rng(self):
        logits = torch.tensor([[1.0, 2.0, 3.0, 4.0, 5.0]])
        a = Sequence([10], 2, SamplingParams(seed=42, temperature=0.8, top_k=4, top_p=0.9))
        b = Sequence([20], 2, SamplingParams(seed=99))
        expected = []
        for i in range(20):
            state = torch.random.get_rng_state().clone()
            token = sample(logits, [a]).item()
            self.assertTrue(torch.equal(state, torch.random.get_rng_state()))
            torch.rand(100)
            mixed = sample(logits.repeat(2, 1), [b, a]).tolist()
            self.assertEqual(token, mixed[1])
            expected.append(token)
            a.append_token(token)
            b.append_token(mixed[0])
        replay = Sequence([10], 2, SamplingParams(seed=42, temperature=0.8, top_k=4, top_p=0.9))
        actual = []
        for _ in range(20):
            token = sample(logits, [replay]).item()
            actual.append(token)
            replay.append_token(token)
        self.assertEqual(actual, expected)

    def test_greedy_ignores_filters_and_does_not_draw_random_numbers(self):
        seq = Sequence([10], 2, SamplingParams(temperature=0, seed=42, top_k=1, top_p=0.1))
        state = torch.random.get_rng_state().clone()
        self.assertEqual(sample(torch.tensor([[2.0, 2.0, 1.0]]), [seq]).item(), 0)
        self.assertTrue(torch.equal(state, torch.random.get_rng_state()))

    def test_recompute_and_ipc_preserve_seed_counter(self):
        seq = Sequence([10, 11], 2, SamplingParams(seed=7))
        seq.append_token(100)
        logits = torch.zeros(1, 64)
        before = request_noise(logits, [seq])
        seq.num_cached_tokens = 0  # Recompute does not remove generated history.
        restored = pickle.loads(pickle.dumps(seq))
        torch.testing.assert_close(before, request_noise(logits, [restored]), rtol=0, atol=0)
        other = Sequence([10, 11], 2, SamplingParams(seed=8))
        other.append_token(100)
        self.assertFalse(torch.equal(before, request_noise(logits, [other])))


if __name__ == "__main__":
    unittest.main()
