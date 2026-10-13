"""Scoring invariants: token coverage and explicit continuation decisions."""

import unittest
from types import SimpleNamespace
from unittest.mock import patch

from benchmarks.evaluate_quality import candidate_prediction, pair_tokens, target_windows


class BaselineQualityTests(unittest.TestCase):
    def test_performance_timestamps_observe_tokens_before_request_completion(self):
        from benchmarks.benchmark_baseline import run_batch
        from myvllm import SamplingParams

        class Scheduler:
            def __init__(self):
                self.sequences, self.steps = [], 0
                self.block_manager = SimpleNamespace(blocks=[SimpleNamespace(ref_count=0)])

            def add_sequence(self, sequence):
                self.sequences.append(sequence)

            def is_finished(self):
                return self.steps == 3

        class Engine:
            def __init__(self):
                self.scheduler = Scheduler()
                self.next_id = 0

            def _make_sequence(self, ids, params):
                self.next_id += 1
                return SimpleNamespace(seq_id=self.next_id, completion_token_ids=[])

            def step(self):
                self.scheduler.steps += 1
                if self.scheduler.steps > 1:
                    for seq in self.scheduler.sequences:
                        seq.completion_token_ids.append(7)
                return (
                    [(s.seq_id, s.completion_token_ids) for s in self.scheduler.sequences]
                    if self.scheduler.is_finished()
                    else [],
                    0,
                    True,
                )

        with (
            patch("torch.cuda.synchronize"),
            patch("time.perf_counter", side_effect=[0, 0.01, 0.02, 0.03, 0.04]),
        ):
            result = run_batch(Engine(), [[1], [2]], SamplingParams(max_tokens=2))
        self.assertEqual(result["completion_tokens"], 4)
        self.assertAlmostEqual(result["requests"][0]["ttft_ms"], 20)
        self.assertAlmostEqual(result["requests"][0]["tpot_ms"], 10)

    def test_sliding_windows_score_every_target_once_including_short_tail(self):
        for length in (1, 2, 511, 512, 513, 1023, 1024, 1025, 1536, 2048, 2143):
            with self.subTest(length=length):
                targets = [
                    begin + i
                    for begin, end, first in target_windows(length, 1024, 512)
                    for i in range(first, end - begin)
                ]
                self.assertEqual(targets, list(range(1, length)))
        with self.assertRaises(ValueError):
            list(target_windows(10, 4, 4))

    def test_continuation_normalization_can_change_prediction_and_handles_ties(self):
        self.assertEqual(candidate_prediction([-3, -4], [1, 4]), 0)
        self.assertEqual(candidate_prediction([-3, -4], [1, 4], True), 1)
        self.assertEqual(candidate_prediction([-3, -3], [2, 2]), 0)
        with self.assertRaises(ValueError):
            candidate_prediction([-3, -4], [0, 2])

    def test_continuation_uses_explicit_boundary_without_special_tokens(self):
        class Tokenizer:
            def encode(self, text, **kwargs):
                self_options.append(kwargs)
                return {"Answer:": [11, 12], " option": [13], "Answer: option": [99]}[text]

        self_options = []
        tokens, first = pair_tokens(Tokenizer(), "Answer:", " option")
        self.assertEqual(tokens, [11, 12, 13])
        self.assertEqual(first, 2)
        self.assertTrue(all(o == {"add_special_tokens": False} for o in self_options))


if __name__ == "__main__":
    unittest.main()
