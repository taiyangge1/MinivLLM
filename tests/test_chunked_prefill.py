import pickle
import random
import unittest

from myvllm.config import normalize_config
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus
from myvllm.sampling_parameters import SamplingParams


def commit(scheduler, batch, token=100):
    scheduler.postprocess(
        batch,
        [
            token if seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq) else None
            for seq in batch
        ],
    )


class ChunkedPrefillTests(unittest.TestCase):
    def test_prompt_larger_than_budget_and_no_intermediate_sampling(self):
        events = []
        scheduler = Scheduler(2, 3, 16, 4, None, events.append, True)
        seq = Sequence(list(range(10)), 4, SamplingParams(max_tokens=2))
        scheduler.add_sequence(seq)
        for expected_cached in (3, 6, 9):
            batch, prefill = scheduler.schedule()
            self.assertTrue(prefill)
            commit(scheduler, batch)
            self.assertEqual(seq.num_cached_tokens, expected_cached)
            self.assertEqual(seq.num_completion_tokens, 0)
            self.assertEqual(len(seq.block_table), (expected_cached + 3) // 4)
        batch, prefill = scheduler.schedule()
        self.assertTrue(prefill)  # Final chunk has only one query, but is still prefill.
        commit(scheduler, batch)
        self.assertEqual(seq.num_cached_tokens, 10)
        self.assertEqual(seq.num_completion_tokens, 1)
        batch, prefill = scheduler.schedule()
        self.assertFalse(prefill)
        commit(scheduler, batch)
        self.assertTrue(seq.is_finished)
        self.assertEqual(seq.num_completion_tokens, 2)
        self.assertEqual(sum(e["event"] == "prefill_chunk" for e in events), 3)

    def test_decode_first_mixed_batch_and_budget(self):
        scheduler = Scheduler(3, 4, 16, 2, None, enable_chunked_prefill=True)
        short = Sequence([10, 11], 2, SamplingParams(max_tokens=4))
        long = Sequence(list(range(9)), 2, SamplingParams(max_tokens=2))
        scheduler.add_sequence(short)
        commit(scheduler, scheduler.schedule()[0])
        scheduler.add_sequence(long)
        batch, prefill = scheduler.schedule()
        self.assertTrue(prefill)
        self.assertEqual(batch, [short, long])
        self.assertEqual([s.num_scheduled_tokens for s in batch], [1, 3])
        commit(scheduler, batch)
        self.assertEqual(short.num_completion_tokens, 2)
        self.assertEqual(long.num_cached_tokens, 3)
        self.assertEqual(long.num_completion_tokens, 0)

    def test_recompute_preserves_generated_tokens(self):
        scheduler = Scheduler(2, 2, 8, 2, None, enable_chunked_prefill=True)
        seq = Sequence([10, 11, 12], 2, SamplingParams(max_tokens=3))
        scheduler.add_sequence(seq)
        commit(scheduler, scheduler.schedule()[0])
        commit(scheduler, scheduler.schedule()[0])
        self.assertEqual(seq.completion_token_ids, [100])
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        self.assertEqual(seq.num_cached_tokens, 0)
        commit(scheduler, scheduler.schedule()[0])
        self.assertEqual(seq.completion_token_ids, [100])
        commit(scheduler, scheduler.schedule()[0], 101)
        self.assertEqual(seq.completion_token_ids, [100, 101])

    def test_invalid_intermediate_sampling_does_not_commit(self):
        scheduler = Scheduler(1, 2, 8, 2, None, enable_chunked_prefill=True)
        seq = Sequence([10, 11, 12], 2)
        scheduler.add_sequence(seq)
        batch, _ = scheduler.schedule()
        with self.assertRaises(ValueError):
            scheduler.postprocess(batch, [100])
        self.assertEqual(seq.num_cached_tokens, 0)
        self.assertEqual(seq.num_completion_tokens, 0)
        restored = pickle.loads(pickle.dumps(seq))
        self.assertEqual(restored.num_scheduled_tokens, 2)

    def test_eos_and_length_limit(self):
        for params, token in (
            (SamplingParams(max_tokens=8), 99),
            (SamplingParams(max_tokens=8, max_model_length=5), 100),
        ):
            scheduler = Scheduler(1, 2, 8, 2, 99, enable_chunked_prefill=True)
            seq = Sequence([10, 11, 12, 13], 2, params)
            scheduler.add_sequence(seq)
            commit(scheduler, scheduler.schedule()[0], token)
            commit(scheduler, scheduler.schedule()[0], token)
            self.assertTrue(seq.is_finished)
            self.assertEqual(seq.num_completion_tokens, 1)
            self.assertEqual(len(scheduler.block_manager.free_block_ids), 8)

    def test_randomized_small_cache_liveness_and_ownership(self):
        rng = random.Random(42)
        preemptions = 0
        for _ in range(80):
            block_size = rng.randint(1, 4)
            blocks = rng.randint(2, 8)
            capacity = block_size * blocks
            events = []
            budget = rng.randint(1, 6)
            scheduler = Scheduler(3, budget, blocks, block_size, None, events.append, True)
            seqs = [
                Sequence(
                    [10] * rng.randint(1, capacity - 1),
                    block_size,
                    SamplingParams(max_tokens=3, max_model_length=capacity),
                )
                for _ in range(4)
            ]
            for seq in seqs:
                scheduler.add_sequence(seq)
            for _ in range(300):
                if scheduler.is_finished():
                    break
                batch, _ = scheduler.schedule()
                self.assertLessEqual(sum(s.num_scheduled_tokens for s in batch), budget)
                self.assertLessEqual(len(scheduler.running), 3)
                self.assertFalse(set(scheduler.waiting) & set(scheduler.running))
                used = [b for s in scheduler.running for b in s.block_table]
                self.assertEqual(len(used), len(set(used)))
                self.assertEqual(set(used), scheduler.block_manager.used_block_ids)
                self.assertEqual(len(used) + len(scheduler.block_manager.free_block_ids), blocks)
                commit(scheduler, batch)
            self.assertTrue(scheduler.is_finished(), (block_size, blocks, budget))
            self.assertTrue(all(s.status == SequenceStatus.FINISHED for s in seqs))
            self.assertEqual(len(scheduler.block_manager.free_block_ids), blocks)
            preemptions += sum(e["event"] == "preempt" for e in events)
        self.assertGreater(preemptions, 0)

    def test_config_and_legacy_rejection(self):
        self.assertFalse(normalize_config({})["enable_chunked_prefill"])
        with self.assertRaises(ValueError):
            normalize_config({"enable_chunked_prefill": "true"})
        scheduler = Scheduler(1, 2, 8, 2, None)
        with self.assertRaises(ValueError):
            scheduler.add_sequence(Sequence([1, 2, 3], 2))


if __name__ == "__main__":
    unittest.main()
