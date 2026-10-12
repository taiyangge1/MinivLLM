import random
import unittest

from myvllm import SamplingParams
from myvllm.config import normalize_config
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence


def commit(scheduler, batch):
    scheduler.postprocess(
        batch,
        [100 if s.num_cached_tokens + s.num_scheduled_tokens == len(s) else None for s in batch],
    )


class PrefillFairnessTests(unittest.TestCase):
    def make_scheduler(self, *, policy="fair", budget=2, chunk=2, blocks=32, aging=3, trace=None):
        return Scheduler(
            4,
            budget,
            blocks,
            2,
            None,
            trace,
            enable_chunked_prefill=True,
            prefill_scheduler=policy,
            max_prefill_chunk_tokens=chunk,
            prefill_aging_steps=aging,
        )

    def test_short_arrival_interrupts_long_prefill_with_spare_slots(self):
        first_token_steps = {}
        for policy in ("fifo", "fair"):
            scheduler = self.make_scheduler(policy=policy)
            long = Sequence([10] * 8, 2, SamplingParams(max_tokens=3))
            short = Sequence([20], 2, SamplingParams(max_tokens=1))
            scheduler.add_sequence(long)
            commit(scheduler, scheduler.schedule()[0])
            scheduler.add_sequence(short)
            for step in range(2, 10):
                commit(scheduler, scheduler.schedule()[0])
                if short.is_finished:
                    first_token_steps[policy] = step
                    break
        self.assertEqual(first_token_steps, {"fifo": 5, "fair": 2})

    def test_equal_prompts_rotate_and_obey_chunk_limit(self):
        scheduler = self.make_scheduler()
        a, b = [Sequence([i] * 8, 2) for i in (10, 20)]
        for seq in (a, b):
            scheduler.add_sequence(seq)
        for expected in (a, b, a, b):
            batch, _ = scheduler.schedule()
            self.assertEqual(batch, [expected])
            self.assertEqual(expected.num_scheduled_tokens, 2)
            commit(scheduler, batch)

    def test_aging_overrides_continuous_new_short_requests(self):
        scheduler = self.make_scheduler(budget=1, chunk=1, aging=3)
        long = Sequence([10] * 12, 2, SamplingParams(max_tokens=1))
        scheduler.add_sequence(long)
        commit(scheduler, scheduler.schedule()[0])
        services = [1]
        for step in range(2, 11):
            scheduler.add_sequence(Sequence([step + 20], 2, SamplingParams(max_tokens=1)))
            batch, _ = scheduler.schedule()
            if long in batch:
                services.append(step)
            commit(scheduler, batch)
        self.assertGreaterEqual(len(services), 3)
        self.assertTrue(all(b - a <= 3 for a, b in zip(services, services[1:])))

    def test_decode_priority_and_total_budget(self):
        scheduler = self.make_scheduler(budget=5, chunk=2)
        decode = Sequence([10], 2, SamplingParams(max_tokens=8))
        scheduler.add_sequence(decode)
        commit(scheduler, scheduler.schedule()[0])
        for token in (20, 30):
            scheduler.add_sequence(Sequence([token] * 8, 2))
        batch, _ = scheduler.schedule()
        self.assertIs(batch[0], decode)
        self.assertEqual([s.num_scheduled_tokens for s in batch], [1, 2, 2])
        self.assertEqual(sum(s.num_scheduled_tokens for s in batch), 5)

    def test_small_cache_pressure_fallback_keeps_progress_and_releases_blocks(self):
        rng = random.Random(13)
        fallbacks = 0
        for _ in range(40):
            blocks = rng.randint(2, 8)
            events = []
            scheduler = self.make_scheduler(
                blocks=blocks,
                budget=rng.randint(1, 5),
                chunk=rng.randint(1, 3),
                trace=events.append,
            )
            for i in range(4):
                scheduler.add_sequence(
                    Sequence(
                        [i + 10] * rng.randint(1, blocks * 2 - 1), 2, SamplingParams(max_tokens=3)
                    )
                )
            for _ in range(500):
                if scheduler.is_finished():
                    break
                batch, _ = scheduler.schedule()
                self.assertLessEqual(
                    sum(s.num_scheduled_tokens for s in batch), scheduler.max_num_batched_tokens
                )
                self.assertLessEqual(len(scheduler.running), 4)
                owned = [b for s in scheduler.running for b in s.block_table]
                self.assertEqual(len(owned), len(set(owned)))
                self.assertEqual(set(owned), scheduler.block_manager.used_block_ids)
                commit(scheduler, batch)
            self.assertTrue(scheduler.is_finished(), (blocks, scheduler.max_num_batched_tokens))
            self.assertEqual(len(scheduler.block_manager.free_block_ids), blocks)
            fallbacks += sum(e.get("kv_pressure_fallback", False) for e in events)
        self.assertGreater(fallbacks, 0)

    def test_first_schedule_time_without_trace_in_both_modes(self):
        for chunked in (False, True):
            scheduler = Scheduler(2, 8, 8, 2, None, enable_chunked_prefill=chunked)
            seq = Sequence([10, 11, 12], 2)
            scheduler.add_sequence(seq)
            self.assertIsNone(seq.first_scheduled_at)
            batch, _ = scheduler.schedule()
            first = seq.first_scheduled_at
            self.assertIsNotNone(first)
            commit(scheduler, batch)
            scheduler.schedule()
            self.assertEqual(seq.first_scheduled_at, first)

    def test_config_validation(self):
        self.assertEqual(normalize_config({})["prefill_scheduler"], "fifo")
        for options in (
            {"prefill_scheduler": "unknown"},
            {"prefill_scheduler": "fair"},
            {"enable_chunked_prefill": True, "max_prefill_chunk_tokens": 0},
            {"prefill_aging_steps": False},
        ):
            with self.assertRaises(ValueError):
                normalize_config(options)


if __name__ == "__main__":
    unittest.main()
