"""Shared, offline experiment provenance. Collection happens outside timed regions."""

import csv
import hashlib
import importlib.metadata
import json
import platform
import subprocess
import sys
from datetime import datetime, timezone
from functools import lru_cache
from pathlib import Path

ROOT = Path(__file__).resolve().parents[3]
SCHEMA_VERSION = 1


def _git(*args):
    result = subprocess.run(
        ["git", "-C", str(ROOT), *args], capture_output=True, text=True, check=False
    )
    return result.stdout.strip() if result.returncode == 0 else None


@lru_cache(maxsize=32)
def _file_hash(path, size, modified_ns):
    """Cache within a process, invalidated by file size or modification time."""
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        while chunk := stream.read(8 * 1024 * 1024):
            digest.update(chunk)
    return digest.hexdigest()


def model_identity(model):
    """Identify local weight contents, metadata and pinned download revisions.

    Download commit records identify pinned HF snapshots.
    Remote IDs are recorded without network calls or guessing a revision.
    """
    if model is None:
        return None
    path = Path(model).expanduser()
    result = {"source": str(model), "revision": None}
    if not path.is_dir():
        return result
    result["local_path"] = str(path.resolve())
    files = sorted(path.glob("*.safetensors"))
    manifest = [
        {
            "name": p.name,
            "bytes": p.stat().st_size,
            "sha256": _file_hash(str(p.resolve()), p.stat().st_size, p.stat().st_mtime_ns),
        }
        for p in files
    ]
    result["weight_manifest"] = manifest
    result["weight_manifest_sha256"] = hashlib.sha256(
        json.dumps(manifest, sort_keys=True).encode()
    ).hexdigest()
    result["metadata_sha256"] = {
        p.name: hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(path.glob("*.json"))
    }
    revisions = set()
    for record in (path / ".cache/huggingface/download").glob("*.metadata"):
        lines = record.read_text().splitlines()
        if lines:
            revisions.add(lines[0])
    if path.parent.name == "snapshots":
        revisions.add(path.name)
    result["download_revisions"] = sorted(revisions)
    if len(revisions) == 1:
        result["revision"] = next(iter(revisions))
    return result


def source_fingerprint():
    # Hash the actual executable sources as well as recording the parent commit.
    # Generated reports are excluded so provenance cannot depend on its own output.
    digest = hashlib.sha256()
    for directory in ("src", "benchmarks", "tests", ".github", "scripts"):
        for path in sorted((ROOT / directory).rglob("*")):
            if path.is_file() and path.suffix in {".py", ".yml", ".yaml"}:
                digest.update(str(path.relative_to(ROOT)).encode() + b"\0" + path.read_bytes())
    for name in (
        "pyproject.toml",
        "uv.lock",
        "benchmarks/baseline_config.json",
        "benchmarks/kivi_config.json",
        "benchmarks/rtn_config.json",
        "benchmarks/awq_config.json",
        "benchmarks/data/manifest.json",
        "benchmarks/data/evaluation.jsonl",
        "benchmarks/data/calibration.jsonl",
        "benchmarks/data/awq_validation.jsonl",
        "benchmarks/data/awq_validation_manifest.json",
    ):
        path = ROOT / name
        if path.exists():
            digest.update(name.encode() + b"\0" + path.read_bytes())
    return digest.hexdigest()


def collect_metadata(model=None):
    packages = {}
    for name in ("torch", "triton", "transformers", "safetensors", "huggingface-hub", "vllm"):
        try:
            packages[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            packages[name] = None
    import torch

    gpu = []
    if torch.cuda.is_available() and torch.cuda.is_initialized():
        for index in range(torch.cuda.device_count()):
            props = torch.cuda.get_device_properties(index)
            gpu.append(
                {
                    "name": props.name,
                    "total_memory_bytes": props.total_memory,
                    "compute_capability": [props.major, props.minor],
                }
            )
    try:
        if torch.cuda.is_available() and not gpu:
            # Controller/aggregator processes should not initialize CUDA solely
            # for metadata; their contexts otherwise consume the child's budget.
            info = subprocess.run(
                [
                    "nvidia-smi",
                    "--query-gpu=name,memory.total,compute_cap",
                    "--format=csv,noheader,nounits",
                ],
                capture_output=True,
                text=True,
                check=False,
            )
            if info.returncode == 0:
                for name, memory, capability in csv.reader(info.stdout.splitlines()):
                    gpu.append(
                        {
                            "name": name.strip(),
                            "total_memory_bytes": int(memory) * 2**20,
                            "compute_capability": [int(x) for x in capability.strip().split(".")],
                        }
                    )
        driver = (
            subprocess.run(
                ["nvidia-smi", "--query-gpu=driver_version", "--format=csv,noheader"],
                capture_output=True,
                text=True,
                check=False,
            )
            if gpu
            else None
        )
    except FileNotFoundError:
        driver = None
    return {
        "created_at_utc": datetime.now(timezone.utc).isoformat(),
        "git_commit": _git("rev-parse", "HEAD"),
        "git_dirty": bool(_git("status", "--porcelain")),
        "source_sha256": source_fingerprint(),
        "python": platform.python_version(),
        "platform": platform.platform(),
        "packages": packages,
        "cuda_runtime": torch.version.cuda,
        "cuda_driver": driver.stdout.strip() if driver and driver.returncode == 0 else None,
        "gpus": gpu,
        "model": model_identity(model),
        "command": sys.argv,
    }


def experiment_report(report, *, model=None, engine_config=None, workload=None, measurement=None):
    """Add the same envelope while retaining benchmark-specific result fields."""
    return {
        **report,
        "schema_version": SCHEMA_VERSION,
        "metadata": collect_metadata(model),
        "engine_config": engine_config or {},
        "workload": workload or {},
        "measurement": measurement or {},
    }


def save_report(path, report):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    # Reject NaN/Infinity rather than emitting nonstandard JSON.
    path.write_text(json.dumps(report, ensure_ascii=False, indent=2, allow_nan=False) + "\n")
