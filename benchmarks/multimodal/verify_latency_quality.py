"""Replay retained official-subset generations after a numerically exact optimization."""

import argparse
import json
import time
from pathlib import Path

import torch

from benchmarks.multimodal.run_quantization import engine_options, request, rows
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.experiment import ROOT, source_fingerprint


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument(
        "--variant",
        required=True,
        choices=["float", "awq_cal12", "awq", "kivi4", "awq_kivi4", "awq_kivi2"],
    )
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    torch.set_num_threads(4)
    fingerprint = source_fingerprint()
    old = json.loads((ROOT / "benchmarks/multimodal/results/quantization.json").read_text())[
        "raw_runs"
    ][a.variant]
    expected = {r["id"]: r for r in old["results"]}
    opts = dict(
        old.get("engine_config", engine_options("awq" if a.variant == "awq_cal12" else a.variant))
    )
    if a.variant == "awq_cal12":
        opts["awq_checkpoint"] = str(ROOT / "artifacts/awq/qwen3-vl-2b-cal12")
    comparisons = []
    start = time.perf_counter()
    with MultimodalLLM(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct", **opts) as engine:
        for row in rows():
            actual = engine.generate(
                request(row),
                SamplingParams(temperature=0, max_tokens=48 if row["task"] == "caption" else 16),
            )
            ref = expected[row["id"]]
            same = actual["token_ids"] == ref["generation_tokens"] and actual["text"] == ref["text"]
            comparisons.append(
                dict(
                    id=row["id"],
                    same=same,
                    actual=actual["token_ids"],
                    expected=ref["generation_tokens"],
                )
            )
            if not same:
                print("MISMATCH", row["id"], actual["text"], ref["text"], flush=True)
            if len(comparisons) % 50 == 0:
                print(a.variant, len(comparisons), flush=True)
    assert source_fingerprint() == fingerprint, "Sources changed during replay"
    result = dict(
        variant=a.variant,
        source_sha256=fingerprint,
        cases=len(comparisons),
        matched=sum(c["same"] for c in comparisons),
        seconds=time.perf_counter() - start,
        comparisons=comparisons,
    )
    a.output.write_text(json.dumps(result, indent=2) + "\n")
    print({k: v for k, v in result.items() if k != "comparisons"}, flush=True)
    assert result["cases"] == result["matched"], "Changed greedy generations"


if __name__ == "__main__":
    main()
