"""Guard the profiler's denominators and nested-range accounting on CPU."""

import json
import tempfile
import unittest
from pathlib import Path

from benchmarks.profile_kivi import analyze, category, union_us


class ProfileAccountingTests(unittest.TestCase):
    def test_overlap_union(self):
        self.assertEqual(union_us([(3, 8), (1, 4), (2, 3), (10, 12)]), 9)
        self.assertEqual(union_us([]), 0)

    def test_raw_kernel_accounting_and_exclusive_stages(self):
        events = [
            dict(cat="user_annotation", name="step/0/0", ts=100, dur=100),
            dict(cat="user_annotation", name="stage/kv_prepare", ts=100, dur=30, tid=1),
            dict(cat="user_annotation", name="stage/kv_page_plan", ts=105, dur=10, tid=1),
            dict(cat="kernel", name="_decode", ts=120, dur=20),
            dict(cat="kernel", name="_compress", ts=130, dur=10),
            dict(cat="gpu_memcpy", name="copy", ts=150, dur=5),
            # Inclusive operator time is deliberately huge and must be ignored.
            dict(cat="cpu_op", name="aten::mm", ts=100, dur=1000),
        ]
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            trace.write_text(json.dumps({"traceEvents": events}))
            result = analyze(trace, [dict(label="step/0/0", phase="decode_flush", wall_ms=0.1)])
        phase = result["phases"]["decode_flush"]
        self.assertAlmostEqual(phase["kernel_ms_per_step"], 0.03)
        self.assertAlmostEqual(phase["gpu_busy_ms_per_step"], 0.025)
        self.assertAlmostEqual(phase["gpu_inactive_percent"], 75)
        self.assertAlmostEqual(
            sum(g["percent_kernel_time"] for g in phase["categories"].values()), 100
        )
        self.assertAlmostEqual(phase["cpu_stage_exclusive_ms_per_step"]["stage/kv_prepare"], 0.02)
        self.assertEqual(result["gpu_events_outside_steps"], 0)

    def test_missing_gpu_activity_is_error(self):
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            trace.write_text(
                json.dumps(
                    {"traceEvents": [dict(cat="user_annotation", name="step/0/0", ts=0, dur=10)]}
                )
            )
            with self.assertRaisesRegex(RuntimeError, "No GPU kernels"):
                analyze(trace, [dict(label="step/0/0", phase="prefill", wall_ms=0.01)])

    def test_fused_dequantization_is_not_counted_twice(self):
        self.assertEqual(category("_prefill"), "attention_including_dequantization")
        self.assertEqual(category("_compress"), "kv_compression")
        self.assertEqual(category("_decode_reduce"), "attention_including_dequantization")
        self.assertEqual(category("unknown_kernel"), "other")

    def test_launch_correlation_handles_gpu_clock_skew(self):
        events = [
            dict(cat="user_annotation", name="step/0/0", ts=100, dur=100),
            dict(cat="cuda_runtime", name="launch", ts=190, dur=1, args={"correlation": 7}),
            dict(cat="kernel", name="_decode", ts=198, dur=5, args={"correlation": 7}),
        ]
        with tempfile.TemporaryDirectory() as directory:
            trace = Path(directory) / "trace.json"
            trace.write_text(json.dumps({"traceEvents": events}))
            result = analyze(trace, [dict(label="step/0/0", phase="decode", wall_ms=0.1)])
        self.assertEqual(result["gpu_events_outside_steps"], 0)
        self.assertEqual(result["clock_boundary_excursions"][0]["outside_us"], 3)
        self.assertEqual(result["phases"]["decode"]["kernel_ms_per_step"], 0.005)


if __name__ == "__main__":
    unittest.main()
