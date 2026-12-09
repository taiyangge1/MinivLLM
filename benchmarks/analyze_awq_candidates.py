"""Paired uncertainty estimates on frozen-candidate quality reports.

Nominal 95% paired bootstrap intervals (10000 resamples, seed939), resampling
Wiki articles, distinct CMRC contexts or ARC questions rather than tokens.
McNemar exact p-values are exploratory, without multiple-testing correction.
"""

import argparse
import json
import math
from pathlib import Path

import torch

from myvllm.utils.experiment import save_report

REPEATS = 10000
SEED = 939


def paired_ppl(a, b, repeats=REPEATS):
    assert [(r["id"], r["tokens"]) for r in a] == [(r["id"], r["tokens"]) for r in b]
    assert len(a) > 0
    tokens = torch.tensor([r["tokens"] for r in a], dtype=torch.float64)
    nll_a = torch.tensor([r["nll"] for r in a], dtype=torch.float64)
    nll_b = torch.tensor([r["nll"] for r in b], dtype=torch.float64)
    index = torch.randint(len(a), (repeats, len(a)), generator=torch.Generator().manual_seed(SEED))
    delta = ((nll_b - nll_a)[index].sum(1) / tokens[index].sum(1)).expm1()
    ci = torch.quantile(delta, torch.tensor([0.025, 0.975], dtype=torch.float64)).tolist()
    return dict(
        samples=len(a),
        relative_ppl_change=math.expm1(float((nll_b - nll_a).sum() / tokens.sum())),
        ci95=ci,
        resampling_unit="article" if a[0]["id"].startswith("wikitext") else "context",
    )


def paired_arc(a, b, tag, repeats=REPEATS):
    assert [r["id"] for r in a] == [r["id"] for r in b]
    ca = [r["predictions"][tag] == r["answer"] for r in a]
    cb = [r["predictions"][tag] == r["answer"] for r in b]
    lost = [r["id"] for r, x, y in zip(a, ca, cb) if x and not y]
    gained = [r["id"] for r, x, y in zip(a, ca, cb) if not x and y]
    delta = torch.tensor([int(y) - int(x) for x, y in zip(ca, cb)], dtype=torch.float64)
    index = torch.randint(len(a), (repeats, len(a)), generator=torch.Generator().manual_seed(SEED))
    ci = torch.quantile(
        delta[index].mean(1) * 100, torch.tensor([0.025, 0.975], dtype=torch.float64)
    ).tolist()
    n = len(lost) + len(gained)
    k = min(len(lost), len(gained))
    p = min(1.0, 2 * sum(math.comb(n, i) for i in range(k + 1)) / 2**n) if n else 1.0
    return dict(
        questions=len(a),
        before=sum(ca),
        after=sum(cb),
        delta_percentage_points=float(delta.mean() * 100),
        ci95_percentage_points=ci,
        lost=lost,
        gained=gained,
        mcnemar_exact_two_sided_p=p,
    )


def analyze(reports):
    comparisons = []
    for model in ["qwen3", "tinyllama"]:
        for collection in ["core", "independent"]:
            arms = {
                x["variant"]: x["report"]
                for x in reports
                if x["model"] == model and x["collection"] == collection
            }
            for before, after in [
                ("local", "local_asym"),
                ("local", "official_asym"),
                ("official_asym", "local_asym"),
                ("float", "local_asym"),
                ("float", "official_asym"),
            ]:
                a, b = arms[before]["per_sample"], arms[after]["per_sample"]
                comparisons.append(
                    dict(
                        model=model,
                        collection=collection,
                        before=before,
                        after=after,
                        ppl={
                            k: paired_ppl(a[k], b[k])
                            for k in ["wikitext2", "cmrc_context", "cmrc_answer"]
                        },
                        arc={k: paired_arc(a["arc"], b["arc"], k) for k in ["raw", "normalized"]},
                    )
                )
    return dict(
        comparisons=comparisons,
        method=dict(
            repeats=REPEATS,
            seed=SEED,
            primary_comparison="local symmetric versus local asymmetric",
            primary_metrics=["wikitext2 perplexity", "ARC token-normalized accuracy"],
            confidence="nominal paired percentile bootstrap95%; article/context/question units",
            limitations="Exploratory multiple models/metrics/comparisons; intervals are not simultaneous and no multiplicity correction. Assumes independent units; topic dependence and public pretraining contamination not excluded.",
        ),
    )


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--workers", required=True, type=Path)
    p.add_argument("--output", required=True, type=Path)
    args = p.parse_args()
    torch.set_num_threads(4)
    reports = [
        dict(
            model=m,
            variant=v,
            collection=c,
            report=json.loads((args.workers / f"{m}-{v}-{c}.json").read_text()),
        )
        for m in ["qwen3", "tinyllama"]
        for v in ["float", "local", "local_asym", "official_asym"]
        for c in ["core", "independent"]
    ]
    save_report(args.output, dict(results=reports, **analyze(reports)))


if __name__ == "__main__":
    main()
