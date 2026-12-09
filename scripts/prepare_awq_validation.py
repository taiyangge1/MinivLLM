"""Prepare a small train-only AWQ diagnostic holdout, disjoint from fixed data.

Optional rebuild dependency: pyarrow==22.0.0, as for prepare_eval_data.py.
Upstream downloads stay in /tmp. This collection must never tune existing weights.
"""

import argparse
import hashlib
import json
import urllib.request
from pathlib import Path

from prepare_eval_data import DATASETS, ROOT, SOURCES, cmrc_candidates, text_hash, wiki_articles


def build(output, cache):
    existing = [
        json.loads(line)
        for name in ("calibration", "evaluation")
        for line in (ROOT / "benchmarks/data" / f"{name}.jsonl").read_text().splitlines()
    ]
    ids = {row["id"] for row in existing}
    titles = {row.get("title") for row in existing if row["dataset"] == "wikitext2"}
    fingerprints = {
        text_hash(row.get("context", row.get("text", row.get("question", "")))) for row in existing
    }
    sources = []
    paths = {}
    cache.mkdir(parents=True, exist_ok=True)
    for source in SOURCES:
        if source["split"] != "train" or source["dataset"] not in ("wikitext", "cmrc2018"):
            continue
        path = cache / (source["dataset"] + Path(source["path"]).suffix)
        if not path.exists():
            urllib.request.urlretrieve(source["url"], path)
        if hashlib.sha256(path.read_bytes()).hexdigest() != source["sha256"]:
            raise ValueError("Pinned upstream SHA256 mismatch")
        sources.append(source)
        paths[source["dataset"]] = path
    candidates = wiki_articles(paths["wikitext"], "train", 4096) + cmrc_candidates(
        paths["cmrc2018"], "train", True
    )
    rows = []
    for dataset in ("wikitext2", "cmrc2018"):
        count = 0
        for row in sorted(
            (r for r in candidates if r["dataset"] == dataset),
            key=lambda r: hashlib.sha256(("awq-heldout-v1:" + r["id"]).encode()).hexdigest(),
        ):
            digest = text_hash(row["text"])
            if (
                row["id"] in ids
                or digest in fingerprints
                or (dataset == "wikitext2" and row["title"] in titles)
            ):
                continue
            rows.append(row)
            ids.add(row["id"])
            fingerprints.add(digest)
            if dataset == "wikitext2":
                titles.add(row["title"])
            count += 1
            if count == 8:
                break
        if count != 8:
            raise ValueError("Insufficient held-out training records")
    output.parent.mkdir(parents=True, exist_ok=True)
    output.write_text("".join(json.dumps(row, ensure_ascii=False) + "\n" for row in rows))
    manifest = dict(
        collection="awq-heldout-v1",
        purpose="Diagnostic only; never tune fixed AWQ artifacts or select on evaluation results",
        samples=16,
        splits=["train"],
        datasets={k: DATASETS[k] for k in ("wikitext2", "cmrc2018")},
        sources=sources,
        selection="SHA256(awq-heldout-v1:+id) order; exclude fixed evaluation/calibration IDs, Wiki titles and exact normalized text/context duplicates; 8 per language",
        sha256=hashlib.sha256(output.read_bytes()).hexdigest(),
        limitations="Exact dedup does not exclude near duplicates or pretraining contamination",
    )
    output.with_name("awq_validation_manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    print("Saved", len(rows), "held-out records", output)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument(
        "--output", type=Path, default=ROOT / "benchmarks/data/awq_validation.jsonl"
    )
    parser.add_argument("--cache", type=Path, default=Path("/tmp/minivllm-awq-opt/upstream"))
    args = parser.parse_args()
    build(args.output, args.cache)
