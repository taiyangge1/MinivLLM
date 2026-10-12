import asyncio
import socket
import threading
import time
import unittest
from concurrent.futures import ThreadPoolExecutor
from types import SimpleNamespace
from unittest.mock import patch

from myvllm import ContinuousBatching, RequestFailed, RequestQueueFull, RequestState, SamplingParams
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence, SequenceStatus


def can_wake_asyncio_from_threads():
    # Some restricted runners deny writes even to asyncio's local self-pipe.
    # Such a runner cannot wake its event loop from executor threads.
    try:
        reader, writer = socket.socketpair()
        try:
            writer.send(b"x")
            return True
        finally:
            reader.close()
            writer.close()
    except OSError:
        return False


class FakeEngine:
    """Real scheduler/cache lifecycle, deterministic CPU tokens, no model/CUDA."""

    def __init__(self, config, trace_callback=None):
        self.config = {"max_num_sequences": 4, "max_cached_blocks": 32, **config}
        self.scheduler = Scheduler(
            self.config["max_num_sequences"],
            4,
            self.config["max_cached_blocks"],
            2,
            99,
            trace_callback=trace_callback,
            enable_chunked_prefill=True,
            enable_prefix_caching=True,
            prefill_scheduler=config.get("prefill_scheduler", "fifo"),
            max_prefill_chunk_tokens=config.get("max_prefill_chunk_tokens"),
            prefill_aging_steps=config.get("prefill_aging_steps", 8),
            tokenizer=SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids))),
        )
        self.tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: " ".join(map(str, ids)))
        self.owner = threading.get_ident()
        self.closed = False
        self.entered_step = threading.Event()
        self.release_step = config.get("release_step")
        self.fail_step = config.get("fail_step", False)

    def check_owner(self):
        if threading.get_ident() != self.owner:
            raise RuntimeError("Engine was accessed from a client thread")

    def add_prompt(self, prompt, params):
        self.check_owner()
        ids = list(prompt.encode()) if isinstance(prompt, str) else prompt
        seq = Sequence(ids, 2, params)
        self.scheduler.add_sequence(seq)
        return seq.seq_id

    def get_sequence(self, sid):
        self.check_owner()
        return self.scheduler.get_sequence(sid)

    def cancel_request(self, sid, reason):
        self.check_owner()
        return self.scheduler.cancel(sid, reason) is not None

    def step(self):
        self.check_owner()
        self.entered_step.set()
        if self.release_step is not None:
            if not self.release_step.wait(3):
                raise RuntimeError("Test step gate timed out")
        time.sleep(0.002)
        if self.fail_step:
            raise RuntimeError("simulated GPU failure")
        seqs, _ = self.scheduler.schedule()
        self.scheduler.postprocess(
            seqs,
            [
                100 if seq.num_cached_tokens + seq.num_scheduled_tokens == len(seq) else None
                for seq in seqs
            ],
        )

    def close(self):
        self.check_owner()
        self.closed = True
        for seq in list(self.scheduler.waiting) + list(self.scheduler.running):
            self.scheduler.cancel(seq.seq_id, "shutdown")


class ContinuousBatchingTests(unittest.TestCase):
    def make_manager(self, config=None, **kwargs):
        engines = []

        def factory(config, **options):
            engine = FakeEngine(config, **options)
            engines.append(engine)
            return engine

        manager = ContinuousBatching(config or {}, _engine_factory=factory, **kwargs)
        self.addCleanup(manager.close, drain=False, timeout=5)
        return manager, engines[0]

    def test_new_request_joins_existing_decode_and_streams_exact_tokens(self):
        events = []
        manager, engine = self.make_manager(trace_callback=events.append)
        first = manager.submit([10, 11], SamplingParams(max_tokens=12), stream=True)
        initial = first.next_event(timeout=2)
        self.assertEqual(initial.token_id, 100)
        second = manager.submit([20] * 9, SamplingParams(max_tokens=3), stream=True)
        second_events = list(second)
        first_events = [initial, *list(first)]
        self.assertEqual(sum(e.token_id is not None for e in first_events), 12)
        self.assertEqual(sum(e.token_id is not None for e in second_events), 3)
        self.assertTrue(first_events[-1].finished)
        self.assertEqual(second_events[-1].finish_reason, "max_tokens")
        self.assertEqual(first.result().token_ids, (100,) * 12)
        self.assertTrue(any(e.get("phase") == "mixed" for e in events))
        manager.close()
        self.assertTrue(engine.closed)
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 32)

    def test_parallel_clients_result_only_and_prompt_snapshot(self):
        gate = threading.Event()
        manager, engine = self.make_manager({"release_step": gate})
        prompt = [10, 11]
        params = SamplingParams(max_tokens=2)
        first = manager.submit(prompt, params)
        self.assertTrue(engine.entered_step.wait(2))
        prompt.clear()
        params.max_tokens = 9
        with ThreadPoolExecutor(max_workers=4) as pool:
            handles = list(
                pool.map(lambda i: manager.submit([i + 20], SamplingParams(max_tokens=2)), range(8))
            )
        gate.set()
        self.assertEqual(len(first.result(timeout=3).token_ids), 2)
        self.assertTrue(all(len(h.result(timeout=3).token_ids) == 2 for h in handles))
        self.assertEqual(manager.stats()["completed"], 9)
        with self.assertRaises(ValueError):
            first.next_event()

    def test_cancel_pending_and_running_and_shared_prefix_refs(self):
        gate = threading.Event()
        manager, engine = self.make_manager({"release_step": gate})
        first = manager.submit([10] * 6, SamplingParams(max_tokens=20), stream=True)
        self.assertTrue(engine.entered_step.wait(2))
        pending = manager.submit([20, 21], SamplingParams(max_tokens=20))
        self.assertTrue(pending.cancel())
        gate.set()
        self.assertEqual(pending.result(timeout=2).finish_reason, "cancelled")
        first.next_event(timeout=2)
        self.assertTrue(first.cancel())
        self.assertEqual(first.result(timeout=2).finish_reason, "cancelled")
        self.assertFalse(first.cancel())
        manager.close()
        self.assertEqual(manager.stats()["cancelled"], 2)
        self.assertEqual(len(engine.scheduler.block_manager.free_block_ids), 32)
        self.assertTrue(all(b.ref_count == 0 for b in engine.scheduler.block_manager.blocks))

    def test_admission_limit_duplicate_ids_and_reused_handle_cannot_cancel_new_request(self):
        gate = threading.Event()
        manager, engine = self.make_manager({"release_step": gate}, max_pending_requests=1)
        old = manager.submit([10], SamplingParams(max_tokens=1), request_id="id")
        self.assertTrue(engine.entered_step.wait(2))
        with self.assertRaises(ValueError):
            manager.submit([20], request_id="id")
        with self.assertRaises(RequestQueueFull):
            manager.submit([20])
        gate.set()
        old.result(timeout=2)
        new = manager.submit([20], SamplingParams(max_tokens=3), request_id="id")
        self.assertFalse(old.cancel())
        self.assertEqual(new.result(timeout=2).finish_reason, "max_tokens")
        self.assertEqual(manager.stats()["rejected"], 1)

    def test_deadline_and_slow_consumer_do_not_block_other_requests(self):
        manager, _ = self.make_manager(max_buffered_tokens=1)
        slow = manager.submit([10], SamplingParams(max_tokens=30), stream=True)
        normal = manager.submit([20], SamplingParams(max_tokens=4))
        deadline = manager.submit([30] * 20, SamplingParams(max_tokens=20), request_timeout=0.003)
        self.assertEqual(slow.result(timeout=2).finish_reason, "slow_consumer")
        self.assertEqual(normal.result(timeout=2).finish_reason, "max_tokens")
        self.assertEqual(deadline.result(timeout=2).finish_reason, "timeout")
        events = list(slow)
        self.assertLessEqual(len(events), 2)  # One token + reserved terminal event.
        self.assertEqual(events[-1].finish_reason, "slow_consumer")

    def test_wait_timeout_does_not_cancel_generation(self):
        gate = threading.Event()
        manager, engine = self.make_manager({"release_step": gate})
        handle = manager.submit([10], SamplingParams(max_tokens=2))
        self.assertTrue(engine.entered_step.wait(2))
        with self.assertRaises(TimeoutError):
            handle.result(timeout=0.001)
        self.assertFalse(handle.done)
        gate.set()
        self.assertEqual(handle.result(timeout=2).finish_reason, "max_tokens")

    def test_invalid_request_isolated_and_worker_failure_notifies_everyone(self):
        manager, _ = self.make_manager()
        invalid = manager.submit([])
        valid = manager.submit([10], SamplingParams(max_tokens=2))
        with self.assertRaises(RequestFailed):
            invalid.result(timeout=2)
        self.assertEqual(valid.result(timeout=2).finish_reason, "max_tokens")
        gate = threading.Event()
        failing, engine = self.make_manager({"release_step": gate, "fail_step": True})
        active = failing.submit([10])
        self.assertTrue(engine.entered_step.wait(2))
        pending = failing.submit([20])
        gate.set()
        for handle in (active, pending):
            with self.assertRaisesRegex(RequestFailed, "simulated GPU failure"):
                handle.result(timeout=2)
            self.assertEqual(handle.snapshot().state, RequestState.FAILED)
        failing.close()
        with self.assertRaises(RuntimeError):
            failing.submit([30])

    def test_shutdown_abort_unblocks_waiters_and_close_timeout(self):
        gate = threading.Event()
        manager, engine = self.make_manager({"release_step": gate})
        handle = manager.submit([10], SamplingParams(max_tokens=30))
        self.assertTrue(engine.entered_step.wait(2))
        with self.assertRaises(TimeoutError):
            manager.close(drain=False, timeout=0.001)
        with self.assertRaises(RuntimeError):
            manager.submit([20])
        gate.set()
        manager.close(drain=False, timeout=2)
        self.assertEqual(handle.result().finish_reason, "shutdown")
        self.assertTrue(engine.closed)
        self.assertEqual(manager.stats()["unfinished"], 0)

    @unittest.skipUnless(
        can_wake_asyncio_from_threads(), "Local asyncio wakeup sockets unavailable"
    )
    def test_async_stream_and_cancelled_async_wait(self):
        manager, _ = self.make_manager()

        async def consume():
            handle = manager.submit([10], SamplingParams(max_tokens=3), stream=True)
            events = [event async for event in handle]
            self.assertEqual(sum(e.token_id is not None for e in events), 3)
            self.assertEqual((await handle.async_result()).finish_reason, "max_tokens")
            handle = manager.submit([20], SamplingParams(max_tokens=30))
            task = asyncio.create_task(handle.async_result())
            await asyncio.sleep(0.001)
            task.cancel()
            with self.assertRaises(asyncio.CancelledError):
                await task
            self.assertEqual((await handle.async_result(timeout=2)).finish_reason, "cancelled")

        asyncio.run(consume())

    def test_startup_failure_is_reported(self):
        def fail(*args, **kwargs):
            raise ValueError("bad checkpoint")

        with self.assertRaisesRegex(RuntimeError, "initialization failed"):
            ContinuousBatching({}, _engine_factory=fail)

    def test_lifecycle_snapshots_and_worker_token_timestamps(self):
        gate = threading.Event()
        manager, engine = self.make_manager({"release_step": gate})
        active = manager.submit([10], SamplingParams(max_tokens=20), stream=True)
        self.assertTrue(engine.entered_step.wait(2))
        self.assertEqual(active.snapshot().state, RequestState.ADMITTED)
        queued = manager.submit([20], SamplingParams(max_tokens=2))
        before = queued.snapshot()
        self.assertEqual(before.state, RequestState.QUEUED)
        queued.cancel()
        gate.set()
        event = active.next_event(timeout=2)
        generating = active.snapshot()
        self.assertEqual(generating.state, RequestState.GENERATING)
        self.assertIsNotNone(event.generated_at)
        self.assertLessEqual(generating.submitted_at, generating.admitted_at)
        self.assertLessEqual(generating.admitted_at, generating.first_token_at)
        self.assertLessEqual(generating.admitted_at, generating.first_scheduled_at)
        self.assertLessEqual(generating.first_scheduled_at, generating.first_token_at)
        active.cancel()
        result = active.result(timeout=2)
        self.assertEqual(active.snapshot().state, RequestState.CANCELLED)
        self.assertEqual(active.snapshot().finished_at, result.finished_at)
        self.assertEqual(active.snapshot().generated_tokens, len(result.token_ids))
        queued.result(timeout=2)
        self.assertIsNone(queued.snapshot().admitted_at)
        self.assertEqual(before.state, RequestState.QUEUED)  # Snapshot stays immutable.
        finished = manager.submit([30], SamplingParams(max_tokens=2))
        finished.result(timeout=2)
        self.assertEqual(finished.snapshot().state, RequestState.COMPLETED)
        invalid = manager.submit([])
        with self.assertRaises(RequestFailed):
            invalid.result(timeout=2)
        self.assertEqual(invalid.snapshot().state, RequestState.FAILED)

    def test_close_failure_is_observable_and_close_is_idempotent(self):
        class CloseFailure(FakeEngine):
            def close(self):
                super().close()
                raise RuntimeError("cleanup failed")

        manager = ContinuousBatching({}, _engine_factory=CloseFailure)
        manager.close()
        manager.close()
        self.assertTrue(manager.stats()["closed"])
        self.assertEqual(manager.stats()["error"], "cleanup failed")

    def test_exclusive_engine_ownership_and_release(self):
        with patch("myvllm.engine.continuous_batching._create_engine", FakeEngine):
            with ContinuousBatching({}):
                with self.assertRaisesRegex(RuntimeError, "initialization failed") as failure:
                    ContinuousBatching({})
                self.assertIn("one ContinuousBatching", str(failure.exception.__cause__))
            with ContinuousBatching({}) as manager:
                result = manager.submit([10], SamplingParams(max_tokens=1)).result(timeout=2)
                self.assertEqual(result.finish_reason, "max_tokens")


class CancellationTests(unittest.TestCase):
    def test_eos_and_model_length_finish_reasons(self):
        for eos, params, sampled, expected in (
            (99, SamplingParams(max_tokens=8), 99, "eos"),
            (None, SamplingParams(max_tokens=8, max_model_length=4), 100, "max_model_length"),
        ):
            scheduler = Scheduler(1, 16, 8, 2, eos)
            seq = Sequence([10, 11, 12], 2, params)
            scheduler.add_sequence(seq)
            batch, _ = scheduler.schedule()
            scheduler.postprocess(batch, [sampled])
            self.assertEqual(seq.finish_reason, expected)

    def test_cancel_one_shared_request_keeps_the_other_blocks_live(self):
        scheduler = Scheduler(2, 16, 8, 2, None, enable_prefix_caching=True)
        first = Sequence([10, 11, 12], 2, SamplingParams(max_tokens=3))
        scheduler.add_sequence(first)
        batch, _ = scheduler.schedule()
        scheduler.postprocess(batch, [100])
        second = Sequence([10, 11, 20], 2, SamplingParams(max_tokens=3))
        scheduler.add_sequence(second)
        batch, _ = scheduler.schedule()
        scheduler.postprocess(batch, [100])
        shared = first.block_table[0]
        self.assertEqual(second.block_table[0], shared)
        self.assertEqual(scheduler.block_manager.blocks[shared].ref_count, 2)
        scheduler.cancel(first.seq_id)
        self.assertEqual(first.status, SequenceStatus.CANCELLED)
        self.assertEqual(first.block_table, [])
        self.assertEqual(scheduler.block_manager.blocks[shared].ref_count, 1)
        self.assertNotIn(shared, scheduler.block_manager.free_block_ids)
        scheduler.cancel(second.seq_id)
        self.assertEqual(len(scheduler.block_manager.free_block_ids), 8)


if __name__ == "__main__":
    unittest.main()
