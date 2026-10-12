import unittest
from types import SimpleNamespace

from test_continuous_batching import FakeEngine

from myvllm import ContinuousBatching, SamplingParams
from myvllm.engine.output import sequence_text
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence


class StoppingTests(unittest.TestCase):
    def run_tokens(self, pieces, stop, *, include=False, max_tokens=30):
        tokenizer = SimpleNamespace(decode=lambda ids, **kwargs: "".join(pieces[t] for t in ids))
        scheduler = Scheduler(2, 32, 32, 2, None, tokenizer=tokenizer)
        seq = Sequence(
            [999],
            2,
            SamplingParams(stop=stop, include_stop_str_in_output=include, max_tokens=max_tokens),
        )
        seq.stream_text = True
        scheduler.add_sequence(seq)
        deltas = []
        for t in pieces:
            batch, _ = scheduler.schedule()
            scheduler.postprocess(batch, [t])
            deltas.append(seq.text_delta)
            seq.text_delta = ""
            if seq.is_finished:
                break
        return seq, deltas, scheduler, tokenizer

    def test_stop_spans_tokens_and_same_token_suffix_is_hidden(self):
        seq, deltas, scheduler, tok = self.run_tokens(
            {100: "Hello ", 101: "<EN", 102: "D>extra"}, "<END>"
        )
        self.assertEqual(deltas, ["Hello ", "", ""])
        self.assertEqual(seq.finish_reason, "stop_string")
        self.assertEqual(seq.stop_reason, "<END>")
        self.assertEqual(sequence_text(seq, tok), "Hello ")
        self.assertEqual(seq.completion_token_ids, [100, 101, 102])
        self.assertFalse(scheduler.block_manager.used_block_ids)

    def test_include_stop_and_earliest_multiple_matches(self):
        seq, deltas, _, _ = self.run_tokens(
            {100: "a", 101: "ENDsuffix"}, ["suffix", "END"], include=True
        )
        self.assertEqual(seq.stop_reason, "END")
        self.assertEqual("".join(deltas), "aEND")

    def test_limit_and_cancellation_flush_unmatched_prefix(self):
        seq, deltas, _, _ = self.run_tokens({100: "a", 101: "<EN"}, "<END>", max_tokens=2)
        self.assertEqual(seq.finish_reason, "max_tokens")
        self.assertEqual("".join(deltas), "a<EN")
        seq, deltas, scheduler, tok = self.run_tokens({100: "a", 101: "<EN"}, "<END>")
        scheduler.cancel(seq.seq_id)
        self.assertEqual("".join(deltas) + seq.text_delta, sequence_text(seq, tok))

    def test_byte_token_utf8_tail_is_not_prematurely_emitted(self):
        pieces = {100: b"\xe4", 101: b"\xbd", 102: b"\xa0", 103: b" END"}
        tokenizer = SimpleNamespace(
            decode=lambda ids, **kwargs: b"".join(pieces[t] for t in ids).decode(
                "utf-8", errors="replace"
            )
        )
        scheduler = Scheduler(1, 32, 16, 2, None, tokenizer=tokenizer)
        seq = Sequence([999], 2, SamplingParams(stop=" END"))
        seq.stream_text = True
        scheduler.add_sequence(seq)
        deltas = []
        for t in pieces:
            batch, _ = scheduler.schedule()
            scheduler.postprocess(batch, [t])
            deltas.append(seq.text_delta)
        self.assertEqual(deltas, ["", "", "你", ""])
        self.assertEqual(seq.output_text, "你")

    def test_result_only_stopping_does_not_require_append_only_decoder(self):
        tok = SimpleNamespace(decode=lambda ids, **kwargs: "ab" if len(ids) == 1 else "AC")
        scheduler = Scheduler(1, 16, 8, 2, None, tokenizer=tok)
        seq = Sequence([10], 2, SamplingParams(stop="AC"))
        scheduler.add_sequence(seq)
        for token in (100, 101):
            batch, _ = scheduler.schedule()
            scheduler.postprocess(batch, [token])
        self.assertEqual(seq.finish_reason, "stop_string")
        self.assertEqual(sequence_text(seq, tok), "")

    def test_custom_stop_token_works_with_ignore_eos_and_raw_ids_retained(self):
        tok = SimpleNamespace(decode=lambda ids, **kwargs: "".join(map(str, ids)))
        scheduler = Scheduler(1, 16, 8, 2, 100, tokenizer=tok)
        seq = Sequence([10], 2, SamplingParams(ignore_eos=True, stop_token_ids=[100]))
        seq.stream_text = True
        scheduler.add_sequence(seq)
        batch, _ = scheduler.schedule()
        scheduler.postprocess(batch, [100])
        self.assertEqual(seq.finish_reason, "stop_token")
        self.assertEqual(seq.completion_token_ids, [100])
        self.assertEqual(sequence_text(seq, tok), "")

    def test_manager_text_stream_stop_cancel_and_slow_consumer(self):
        with ContinuousBatching({}, _engine_factory=FakeEngine) as manager:
            stopped = manager.submit([10], SamplingParams(stop="100 100"), stream=True)
            events = list(stopped)
            result = stopped.result(timeout=2)
            self.assertEqual(result.finish_reason, "stop_string")
            self.assertEqual(result.stop_reason, "100 100")
            self.assertEqual("".join(e.text_delta for e in events), result.text)
            self.assertEqual(result.text, "")
            cancelled = manager.submit(
                [20], SamplingParams(stop="100 STOP", max_tokens=20), stream=True
            )
            first = cancelled.next_event(timeout=2)
            cancelled.cancel()
            remaining = list(cancelled)
            self.assertEqual(
                first.text_delta + "".join(e.text_delta for e in remaining), cancelled.result().text
            )
            self.assertEqual(manager.stats()["completed"], 1)
        with ContinuousBatching({}, _engine_factory=FakeEngine, max_buffered_tokens=1) as manager:
            slow = manager.submit([10], SamplingParams(stop="100 STOP", max_tokens=20), stream=True)
            result = slow.result(timeout=2)
            self.assertEqual(result.finish_reason, "slow_consumer")
            self.assertEqual("".join(e.text_delta for e in slow), result.text)


if __name__ == "__main__":
    unittest.main()
