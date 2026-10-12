import random
import unittest
from collections import Counter

from myvllm.config import normalize_config
from myvllm.engine.block_manager import BlockManager
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_parameters import SamplingParams


def committed(manager, tokens):
    seq = Sequence(tokens, manager.block_size)
    manager.allocate(seq)
    seq.num_cached_tokens = len(seq)
    manager.publish(seq)
    return seq


class PrefixCacheTests(unittest.TestCase):
    def test_config_opt_in(self):
        self.assertFalse(normalize_config({})["enable_prefix_caching"])
        with self.assertRaises(ValueError):
            normalize_config({"enable_prefix_caching": 1})

    def test_full_blocks_shared_tail_private_and_refs(self):
        manager = BlockManager(8, 4, True)
        first = committed(manager, list(range(10)))
        second = Sequence(list(range(8)) + [90, 91], 4)
        manager.allocate(second)
        self.assertEqual(second.num_cached_tokens, 8)
        self.assertEqual(first.block_table[:2], second.block_table[:2])
        self.assertNotEqual(first.block_table[2], second.block_table[2])
        shared = first.block_table[:2]
        manager.deallocate(first)
        for i in shared:
            self.assertEqual(manager.blocks[i].ref_count, 1)
            self.assertNotIn(i, manager.free_block_ids)
        manager.deallocate(second)
        self.assertEqual(len(manager.free_block_ids), 8)
        third = Sequence(list(range(10)), 4)
        manager.allocate(third)
        self.assertEqual(third.num_cached_tokens, 8)
        self.assertEqual(third.block_table[:2], shared)

    def test_aligned_prompt_leaves_logits_query(self):
        manager = BlockManager(6, 4, True)
        first = committed(manager, list(range(12)))
        manager.deallocate(first)
        second = Sequence(list(range(12)), 4)
        manager.allocate(second)
        self.assertEqual(second.num_cached_tokens, 8)
        self.assertEqual(len(second) - second.num_cached_tokens, 4)

    def test_hash_contains_preceding_tokens(self):
        manager = BlockManager(8, 2, True)
        first = committed(manager, [1, 2, 3, 4, 5])
        manager.deallocate(first)
        self.assertEqual(manager.get_prefix(Sequence([9, 2, 3, 4, 5], 2)), [])
        self.assertEqual(len(manager.get_prefix(Sequence([1, 2, 3, 9, 5], 2))), 1)

    def test_only_successfully_committed_full_blocks_published(self):
        manager = BlockManager(6, 4, True)
        first = Sequence(list(range(10)), 4)
        manager.allocate(first)
        self.assertEqual(manager.cached_blocks, {})
        first.num_cached_tokens = 3
        manager.publish(first)
        self.assertEqual(manager.cached_blocks, {})
        first.num_cached_tokens = 4
        manager.publish(first)
        self.assertEqual(len(manager.cached_blocks), 1)
        self.assertEqual(len(manager.get_prefix(Sequence(list(range(10)), 4))), 1)

    def test_lru_eviction_never_reclaims_live_shared_block(self):
        manager = BlockManager(3, 2, True)
        first = committed(manager, [1, 2, 3])
        prefix_id = first.block_table[0]
        manager.deallocate(first)
        second = Sequence([1, 2, 9], 2)
        manager.allocate(second)
        self.assertEqual(second.block_table[0], prefix_id)
        third = committed(manager, [7, 8])
        manager.deallocate(third)
        fourth = Sequence([5, 6], 2)
        manager.allocate(fourth)
        self.assertNotEqual(fourth.block_table[0], prefix_id)
        self.assertEqual(manager.blocks[prefix_id].ref_count, 1)
        self.assertEqual(manager.cache_stats()["evictions"], 1)

    def test_duplicate_misses_and_clear_active(self):
        manager = BlockManager(8, 2, True)
        a, b = Sequence([1, 2, 3], 2), Sequence([1, 2, 4], 2)
        manager.allocate(a)
        manager.allocate(b)
        for seq in (a, b):
            seq.num_cached_tokens = 3
            manager.publish(seq)
        self.assertEqual(len(manager.cached_blocks), 1)
        self.assertNotEqual(a.block_table[0], b.block_table[0])
        manager.clear_prefix_cache()
        self.assertEqual(manager.cached_blocks, {})
        self.assertEqual(len(manager.used_block_ids), 4)
        for seq in (a, b):
            manager.deallocate(seq)
        self.assertEqual(len(manager.free_block_ids), 8)

    def test_scheduler_reuse_and_budget_in_both_modes(self):
        for chunked in (False, True):
            with self.subTest(chunked=chunked):
                events = []
                scheduler = Scheduler(3, 16, 16, 4, None, events.append, chunked, True)
                params = SamplingParams(max_tokens=1, ignore_eos=True)
                original = Sequence(list(range(13)), 4, params)
                scheduler.add_sequence(original)
                seqs, _ = scheduler.schedule()
                scheduler.postprocess(seqs, [100])
                a = Sequence(list(range(13)), 4, params)
                b = Sequence(list(range(12)) + [50], 4, params)
                scheduler.add_sequence(a)
                scheduler.add_sequence(b)
                seqs, prefill = scheduler.schedule()
                self.assertTrue(prefill)
                self.assertEqual(seqs, [a, b])
                self.assertEqual([s.num_scheduled_tokens for s in seqs], [1, 1])
                self.assertEqual(a.block_table[:3], b.block_table[:3])
                self.assertEqual(scheduler.block_manager.blocks[a.block_table[0]].ref_count, 2)
                scheduler.postprocess(seqs, [100, 101])
                self.assertTrue(scheduler.is_finished())
                self.assertEqual(scheduler.block_manager.cache_stats()["hit_tokens"], 24)
                self.assertTrue(
                    any(e["event"] == "prefix_cache" and e["hit_tokens"] == 12 for e in events)
                )

    def test_preemption_reuses_committed_history(self):
        scheduler = Scheduler(
            2, 4, 8, 2, None, enable_chunked_prefill=True, enable_prefix_caching=True
        )
        seq = Sequence(list(range(9)), 2, SamplingParams(max_tokens=4))
        scheduler.add_sequence(seq)
        batch, _ = scheduler.schedule()
        scheduler.postprocess(batch, [None])
        table = seq.block_table[:]
        scheduler.running.remove(seq)
        scheduler.preempt(seq)
        batch, _ = scheduler.schedule()
        self.assertEqual(seq.num_cached_tokens, 4)
        self.assertEqual(seq.num_scheduled_tokens, 4)
        self.assertEqual(seq.block_table[:2], table)
        scheduler.postprocess(batch, [None])

    def test_admission_does_not_pin_hits_without_suffix_capacity(self):
        manager = BlockManager(2, 2, True)
        first = committed(manager, [1, 2, 3, 4])
        manager.deallocate(first)
        seq = Sequence([1, 2, 3, 4, 5], 2)
        # Two idle hits consume both blocks: no space for a logits query.
        cached, capacity = manager.prefix_capacity(seq)
        self.assertEqual((cached, capacity), (4, 0))
        self.assertFalse(manager.can_allocate(seq))
        self.assertEqual(len(manager.free_block_ids), 2)
        self.assertEqual(seq.block_table, [])

    def test_randomized_shared_ownership_and_liveness(self):
        for seed in range(12):
            rng = random.Random(seed)
            scheduler = Scheduler(
                4, 5, 12, 2, None, enable_chunked_prefill=True, enable_prefix_caching=True
            )
            for wave in range(3):
                for _ in range(6):
                    tokens = [1, 2, 3, 4] + [
                        rng.randrange(5, 10) for _ in range(rng.randrange(1, 5))
                    ]
                    scheduler.add_sequence(
                        Sequence(tokens, 2, SamplingParams(max_tokens=3, ignore_eos=True))
                    )
                for step in range(300):
                    if scheduler.is_finished():
                        break
                    batch, _ = scheduler.schedule()
                    scheduler.postprocess(
                        batch,
                        [
                            rng.randrange(10, 20)
                            if s.num_cached_tokens + s.num_scheduled_tokens == len(s)
                            else None
                            for s in batch
                        ],
                    )
                    manager = scheduler.block_manager
                    refs = Counter(i for s in scheduler.running for i in s.block_table)
                    self.assertEqual(set(refs), manager.used_block_ids)
                    self.assertEqual(set(refs) | set(manager.free_block_ids), set(range(12)))
                    self.assertFalse(set(refs) & set(manager.free_block_ids))
                    for block in manager.blocks:
                        self.assertEqual(block.ref_count, refs[block.block_id])
                        if block.cache_key is not None:
                            self.assertEqual(manager.cached_blocks[block.cache_key], block.block_id)
                else:
                    self.fail(f"Scheduler stalled: seed={seed} wave={wave}")
                self.assertEqual(len(scheduler.block_manager.free_block_ids), 12)


if __name__ == "__main__":
    unittest.main()
