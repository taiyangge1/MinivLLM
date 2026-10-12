import threading
import unittest

from test_continuous_batching import FakeEngine

from benchmarks.benchmark_online import arrival_offsets, distribution, run_load, summarize
from benchmarks.benchmark_online_sweep import aggregate_trials
from myvllm import ContinuousBatching


class OnlineLoadTests(unittest.TestCase):
    def make_manager(self, config=None, **options):
        manager = ContinuousBatching(config or {}, _engine_factory=FakeEngine, **options)
        self.addCleanup(manager.close, drain=False)
        return manager

    def test_arrivals_and_empty_metrics(self):
        self.assertEqual(arrival_offsets(4, 2, "fixed", 42), [0, 0.5, 1, 1.5])
        self.assertEqual(arrival_offsets(4, 2, "burst", 42), [0] * 4)
        self.assertEqual(arrival_offsets(8, 10, "poisson", 1), arrival_offsets(8, 10, "poisson", 1))
        self.assertIsNone(distribution([])["p95"])
        self.assertEqual(distribution([10])["p99"], 10)
        self.assertEqual(distribution([0, 100])["p95"], 95)
        self.assertIsNone(summarize([], 1)["completed_ttft_ms"]["mean"])

    def test_slo_counts_rejections_and_separates_short_long(self):
        good = {
            "kind": "short",
            "outcome": "completed",
            "finish_reason": "max_tokens",
            "generated_tokens": 3,
            "ttft_ms": 10,
            "e2e_ms": 30,
            "itl_ms": [10, 10],
            "tpot_ms": 10,
            "submission_lag_ms": 0,
        }
        bad = {**good, "kind": "long", "ttft_ms": 200}
        rejected = {"kind": "short", "outcome": "rejected", "submission_lag_ms": 0}
        cancelled = {
            "kind": "long",
            "outcome": "cancelled",
            "finish_reason": "timeout",
            "generated_tokens": 0,
            "submission_lag_ms": 0,
        }
        summary = summarize([good, bad, rejected, cancelled], 1, ttft_slo_ms=100)
        self.assertEqual(summary["all"]["slo_met_fraction_of_offered"], 0.25)
        self.assertEqual(summary["all"]["slo_met_fraction_of_completed"], 0.5)
        self.assertEqual(summary["by_kind"]["short"]["ttft_ms"]["p95"], 10)
        self.assertEqual(summary["by_kind"]["long"]["ttft_ms"]["p95"], 200)
        self.assertEqual(summary["by_kind"]["short"]["slo_met_fraction_of_offered"], 0.5)
        self.assertEqual(summary["all"]["goodput_requests_per_second"], 1)
        truncated = {**good, "length_satisfied": False}
        self.assertEqual(summarize([truncated], 1)["all"]["slo_met_requests"], 0)

    def test_repeat_aggregation_requires_every_trial_and_valid_load_generator(self):
        good = {
            "kind": "short",
            "outcome": "completed",
            "finish_reason": "max_tokens",
            "generated_tokens": 3,
            "ttft_ms": 10,
            "e2e_ms": 30,
            "itl_ms": [10],
            "tpot_ms": 10,
            "submission_lag_ms": 0,
        }
        normal = summarize([good], 1)
        slow = summarize([{**good, "ttft_ms": 2000}], 1)
        lagging = summarize([{**good, "submission_lag_ms": 100}], 1)
        trials = [
            {"mode": "fair", "execution": "eager", "rate": rate, "summary": summary}
            for rate, summary in (
                (2, normal),
                (2, normal),
                (8, normal),
                (8, slow),
                (20, normal),
                (20, lagging),
            )
        ]
        report = aggregate_trials(trials)
        self.assertEqual(report["tested_capacity"][0]["highest_tested_qualifying_rate"], 2)
        self.assertEqual(
            [p["meets_targets_in_all_trials"] for p in report["points"]], [True, False, False]
        )
        self.assertEqual(report["points"][1]["short_ttft_p95_ms"]["median"], 1005)

    def test_open_loop_burst_rejects_without_waiting_for_completions(self):
        gate = threading.Event()
        manager = self.make_manager({"release_step": gate}, max_pending_requests=2)
        timer = threading.Timer(0.05, gate.set)
        timer.start()
        self.addCleanup(timer.join)
        result = run_load(
            manager, [[10], [20] * 9], count=12, rate=100, arrivals="burst", max_tokens=4
        )
        self.assertEqual(result["summary"]["outcomes"], {"completed": 2, "rejected": 10})
        self.assertEqual(result["workload_counters"]["accepted"], 2)
        self.assertEqual(result["workload_counters"]["rejected"], 10)
        self.assertEqual(result["manager_stats"]["used_kv_blocks"], 0)
        for record in result["requests"]:
            if record["outcome"] == "completed":
                self.assertGreaterEqual(record["engine_queue_ms"], 0)
                self.assertGreaterEqual(record["first_token_after_schedule_ms"], 0)
                self.assertAlmostEqual(
                    record["ttft_ms"],
                    record["admission_ms"]
                    + record["engine_queue_ms"]
                    + record["first_token_after_schedule_ms"],
                )
        self.assertEqual(len(result["requests"]), 12)

    def test_streamed_mixed_load_cancel_deadline_and_accounting(self):
        manager = self.make_manager(max_buffered_tokens=64)
        result = run_load(
            manager,
            [[10], [20] * 9],
            count=12,
            rate=500,
            max_tokens=8,
            cancel_every=3,
            timeout_every=4,
            request_timeout=0.001,
        )
        summary = result["summary"]
        self.assertEqual(sum(summary["outcomes"].values()), 12)
        self.assertGreater(summary["outcomes"]["completed"], 0)
        self.assertGreater(summary["finish_reasons"]["cancelled"], 0)
        self.assertGreater(summary["finish_reasons"]["timeout"], 0)
        self.assertNotIn("failed", summary["outcomes"])
        self.assertEqual(
            result["workload_counters"]["generated_tokens"],
            sum(r["generated_tokens"] for r in result["requests"]),
        )
        self.assertEqual(summary["completed_ttft_ms"]["count"], summary["outcomes"]["completed"])
        self.assertEqual(result["manager_stats"]["unfinished"], 0)
        self.assertEqual(result["manager_stats"]["used_kv_blocks"], 0)


if __name__ == "__main__":
    unittest.main()
