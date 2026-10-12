import unittest

from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_parameters import SamplingParams


class RequestTraceTests(unittest.TestCase):
    def test_cache_progress_and_finished_snapshot(self):
        events = []
        scheduler = Scheduler(2, 16, 4, 2, None, trace_callback=events.append)
        seq = Sequence([10, 11], 2, SamplingParams(max_tokens=2))
        scheduler.add_sequence(seq)
        batch, prefill = scheduler.schedule()
        self.assertTrue(prefill)
        scheduler.postprocess(batch, [12])
        token_snapshot = events[-1]["sequences"][0]
        self.assertEqual(token_snapshot["num_cached_tokens"], 2)
        self.assertEqual(token_snapshot["num_tokens"], 3)
        batch, prefill = scheduler.schedule()
        self.assertFalse(prefill)
        scheduler.postprocess(batch, [13])
        self.assertEqual(events[-2]["sequences"][0]["num_cached_tokens"], 3)
        self.assertEqual(events[-1]["event"], "finish")
        self.assertEqual(events[-1]["sequences"][0]["status"], "FINISHED")
        self.assertEqual(events[-1]["sequences"][0]["block_table"], [])
        self.assertEqual(events[-1]["free_blocks"], 4)
        # Snapshots must survive subsequent token mutation and block recycling.
        self.assertEqual(token_snapshot["token_ids"], [10, 11, 12])
        self.assertEqual(token_snapshot["block_table"], [0])

    def test_preemption_trace_and_recompute(self):
        events = []
        scheduler = Scheduler(2, 16, 3, 2, None, trace_callback=events.append)
        for ids in ([10, 11, 12], [20, 21]):
            scheduler.add_sequence(Sequence(ids, 2, SamplingParams(max_tokens=4)))
        for _ in range(30):
            if scheduler.is_finished():
                break
            batch, _ = scheduler.schedule()
            scheduler.postprocess(batch, [100] * len(batch))
        self.assertTrue(scheduler.is_finished())
        preemptions = [event for event in events if event["event"] == "preempt"]
        self.assertTrue(preemptions)
        for event in preemptions:
            seq = event["sequences"][0]
            self.assertEqual(seq["status"], "WAITING")
            self.assertEqual(seq["num_cached_tokens"], 0)
            self.assertEqual(seq["block_table"], [])
            self.assertTrue(event["released_blocks"])
            self.assertIn(seq["seq_id"], event["waiting"])
        self.assertEqual(events[-1]["free_blocks"], 3)


if __name__ == "__main__":
    unittest.main()
