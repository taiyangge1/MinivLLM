"""Collect real hardware counters after enabling driver counter access.

On WSL2, enable access in the Windows host NVIDIA Control Panel first.

No passwords are read or stored by this program. It does not change the driver
profiling policy or clock settings. Reports and caches live under output-dir.
"""

import argparse
import csv
import hashlib
import io
import json
import os
import subprocess
import sys
from pathlib import Path

from myvllm.utils.experiment import ROOT, source_fingerprint

PRODUCTION = [
    (role, m, "dense" if m == 512 else "baseline")
    for role in ["gate_up", "down_proj"]
    for m in [128, 256, 512]
]
FOCUS = PRODUCTION + [
    ("gate_up", 128, "stages_2"),
    ("gate_up", 256, "stages_2"),
    ("gate_up", 256, "half_n"),
    ("gate_up", 512, "baseline"),
    ("down_proj", 128, "half_n"),
    ("down_proj", 128, "stages_2"),
    ("down_proj", 256, "half_n"),
    ("down_proj", 512, "baseline"),
]
PIPELINE = [
    ("gate_up", 256, "baseline"),
    ("gate_up", 256, "stages_2"),
    ("down_proj", 128, "baseline"),
    ("down_proj", 128, "half_n_stages2"),
]


def raw_csv(text):
    """Keep vendor metric names/units, no synthetic utilization estimates."""
    rows = list(csv.reader(io.StringIO(text)))
    index = next((i for i, row in enumerate(rows) if "Metric Name" in row), None)
    if index is not None:
        header = rows[index]
        return [
            dict(zip(header, row, strict=True))
            for row in rows[index + 1 :]
            if len(row) == len(header)
        ]
    # NCU 2023.3 exports the raw page as columns, with a separate units row.
    index = next((i for i, row in enumerate(rows) if "Kernel Name" in row and "CC" in row), None)
    if index is None or index + 1 >= len(rows):
        return []
    header, units = rows[index : index + 2]
    if len(units) != len(header) or units[0]:
        raise ValueError("Expected an NCU raw CSV units row")
    identity_end = header.index("CC") + 1
    metrics = []
    for row in rows[index + 2 :]:
        if len(row) != len(header) or not row[0]:
            continue
        identity = dict(zip(header[:identity_end], row[:identity_end], strict=True))
        for name, unit, value in zip(
            header[identity_end:], units[identity_end:], row[identity_end:], strict=True
        ):
            metrics.append(
                dict(identity, **{"Metric Name": name, "Metric Unit": unit, "Metric Value": value})
            )
    return metrics


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--ncu", type=Path, default=Path("/usr/local/cuda-12.3/bin/ncu"))
    p.add_argument(
        "--output-dir", type=Path, default=ROOT / "artifacts/profiles/w4-prefill-operator/ncu"
    )
    p.add_argument("--suite", choices=["production", "focus", "pipeline"], default="focus")
    p.add_argument("--replay-mode", choices=["application", "kernel"], default="application")
    args = p.parse_args()
    out = args.output_dir.resolve()
    out.mkdir(parents=True, exist_ok=True)
    for name in ["cuda-cache", "triton-cache", "torch-cache"]:
        (out / name).mkdir(exist_ok=True)
    env = os.environ.copy()
    env.update(
        PYTHONDONTWRITEBYTECODE="1",
        CUDA_CACHE_PATH=str(out / "cuda-cache"),
        TRITON_CACHE_DIR=str(out / "triton-cache"),
        TORCHINDUCTOR_CACHE_DIR=str(out / "torch-cache"),
    )
    records = []
    fingerprint = source_fingerprint()
    cases = {"focus": FOCUS, "production": PRODUCTION, "pipeline": PIPELINE}[args.suite]
    for role, m, variant in cases:
        label = f"{role}-{m}-{variant}"
        base = out / label
        command = [
            str(args.ncu),
            "--section",
            "LaunchStats",
            "--section",
            "Occupancy",
            "--section",
            "SpeedOfLight",
            "--section",
            "ComputeWorkloadAnalysis",
            "--section",
            "MemoryWorkloadAnalysis",
            "--section",
            "MemoryWorkloadAnalysis_Tables",
            "--section",
            "SourceCounters",
            "--section",
            "WarpStateStats",
            "--section",
            "SchedulerStats",
            "--clock-control",
            "none",
            "--cache-control",
            "none",
            "--replay-mode",
            args.replay_mode,
            "--profile-from-start",
            "off",
            "--target-processes",
            "all",
            "--force-overwrite",
            "-o",
            str(base),
            sys.executable,
            "-m",
            "benchmarks.operators.profile_w4_prefill",
            "--mode",
            "capture",
            "--role",
            role,
            "--m",
            str(m),
            "--variant",
            variant,
            "--output",
            str(base) + ".capture.json",
        ]
        result = subprocess.run(command, cwd=ROOT, env=env, capture_output=True, text=True)
        (out / (label + ".log")).write_text(result.stdout + result.stderr)
        report = out / (label + ".ncu-rep")
        row = dict(
            role=role,
            m=m,
            variant=variant,
            command=command,
            returncode=result.returncode,
            log_path=str(out / (label + ".log")),
        )
        if result.returncode == 0 and report.exists():
            exported = subprocess.run(
                [str(args.ncu), "--import", str(report), "--page", "raw", "--csv"],
                capture_output=True,
                text=True,
            )
            (out / (label + ".csv")).write_text(exported.stdout)
            (out / (label + ".export.log")).write_text(exported.stderr)
            row.update(
                report_path=str(report),
                report_sha256=hashlib.sha256(report.read_bytes()).hexdigest(),
                metrics=raw_csv(exported.stdout),
                export_returncode=exported.returncode,
            )
        records.append(row)
        data = dict(
            complete=len(records) == len(cases)
            and all(
                r["returncode"] == 0 and r.get("export_returncode") == 0 and r.get("metrics")
                for r in records
            ),
            source_sha256=fingerprint,
            uid=os.geteuid(),
            cache_control="none",
            clock_control="none",
            replay_mode=args.replay_mode,
            application_warmups=3,
            application_warmup_seconds=1.0,
            scope="Warm-cache isolated operator; no model throughput claim",
            records=records,
        )
        (out / "index.json").write_text(json.dumps(data, ensure_ascii=False, indent=2) + "\n")
        print(
            label,
            "returncode",
            result.returncode,
            "metric rows",
            len(row.get("metrics", [])),
            flush=True,
        )
        if result.returncode:
            print(result.stderr[-1500:] + result.stdout[-1500:], file=sys.stderr)
            raise SystemExit(result.returncode)
    assert fingerprint == source_fingerprint()


if __name__ == "__main__":
    main()
