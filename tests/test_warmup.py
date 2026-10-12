import unittest

from myvllm.engine.warmup import plan_warmup


class WarmupPlanTests(unittest.TestCase):
    def test_small_chunk_budget_covers_many_sampling_rows_and_partial_chunks(self):
        config = {
            "max_num_batched_tokens": 64,
            "max_num_sequences": 16,
            "max_model_length": 2048,
            "enable_chunked_prefill": True,
        }
        cases = {case.name: case for case in plan_warmup(config)}
        self.assertEqual(sum(cases["prefill_tokens"].queries), 64)
        self.assertEqual(cases["prefill_requests"].logit_rows, 16)
        self.assertEqual(cases["decode"].contexts, (2048,) * 16)
        self.assertEqual(cases["partial_prefill"].logit_rows, 0)
        self.assertEqual(cases["mixed_requests"].logit_rows, 15)
        self.assertEqual(sum(cases["mixed_requests"].queries), 64)

    def test_full_prefill_includes_budget_remainder(self):
        config = {
            "max_num_batched_tokens": 4096,
            "max_num_sequences": 16,
            "max_model_length": 1500,
            "enable_chunked_prefill": False,
        }
        cases = {case.name: case for case in plan_warmup(config)}
        self.assertEqual(cases["prefill_tokens"].queries, (1500, 1500, 1096))
        self.assertEqual(sum(cases["prefill_requests"].queries), 4096)
        self.assertEqual(cases["prefill_requests"].logit_rows, 16)

    def test_shapes_obey_limits_and_unique(self):
        for budget in (1, 2, 7, 32):
            for length in (1, 2, 5, 64):
                for sequences in (1, 2, 16):
                    for chunked in (False, True):
                        config = {
                            "max_num_batched_tokens": budget,
                            "max_num_sequences": sequences,
                            "max_model_length": length,
                            "enable_chunked_prefill": chunked,
                        }
                        cases = plan_warmup(config)
                        shapes = set()
                        for case in cases:
                            self.assertLessEqual(sum(case.queries), budget)
                            self.assertLessEqual(len(case.queries), sequences)
                            self.assertEqual(len(case.queries), len(case.contexts))
                            self.assertEqual(len(case.queries), len(case.lengths))
                            for query, end, size in zip(case.queries, case.contexts, case.lengths):
                                self.assertTrue(0 < query <= end <= size <= length)
                            shape = (case.queries, case.contexts, case.lengths, case.is_prefill)
                            self.assertNotIn(shape, shapes)
                            shapes.add(shape)


if __name__ == "__main__":
    unittest.main()
