"""Paired image bootstrap for the fixed official-score VL subsets."""

import argparse
import json
from pathlib import Path

import numpy as np


def compare(reference, candidate, task, repeats=10000, seed=939):
    a = {r["id"]: r for r in reference["results"] if r["task"] == task}
    b = {r["id"]: r for r in candidate["results"] if r["task"] == task}
    if not a or set(a) != set(b):
        raise ValueError("Paired evaluation requires exactly the same nonempty case IDs")
    if reference["workload"]["evaluation_sha256"] != candidate["workload"]["evaluation_sha256"]:
        raise ValueError("Evaluation identity differs")
    x = np.array([a[k]["official_accuracy"] for k in a], dtype=np.float64)
    y = np.array([b[k]["official_accuracy"] for k in a], dtype=np.float64)
    indices = np.random.default_rng(seed).integers(0, len(x), size=(repeats, len(x)))
    delta = y - x
    ci = np.quantile(delta[indices].mean(-1), [0.025, 0.975]) * 100
    return dict(
        cases=len(x),
        reference_score=100 * float(x.mean()),
        candidate_score=100 * float(y.mean()),
        delta_percentage_points=100 * float(delta.mean()),
        paired_bootstrap_95_ci_pp=ci.tolist(),
        improved=int((delta > 0).sum()),
        degraded=int((delta < 0).sum()),
        unchanged=int((delta == 0).sum()),
        bootstrap_repeats=repeats,
        seed=seed,
        interpretation="Descriptive paired image-bootstrap on this fixed window-sampled subset; not a full-population confidence guarantee or equivalence test.",
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--reference", type=Path, required=True)
    p.add_argument("--candidate", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    a = p.parse_args()
    ref = json.loads(a.reference.read_text())
    candidate = json.loads(a.candidate.read_text())
    result = {task: compare(ref, candidate, task) for task in ("vqa", "ocr")}
    a.output.write_text(json.dumps(result, indent=2, allow_nan=False) + "\n")
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
