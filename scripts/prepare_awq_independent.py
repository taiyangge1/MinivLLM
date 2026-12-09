"""Fixed independent AWQ quality set; selection must follow candidate freeze.

Rebuild optionally needs pyarrow==22.0.0. Only three pinned public source files
are cached in /tmp. Core evaluation/calibration data are never overwritten.
"""

import argparse
import hashlib
import json
import sys
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
from scripts.prepare_eval_data import (  # noqa: E402
    DATASETS,
    SOURCES,
    arc_candidates,
    cmrc_candidates,
    text_hash,
    wiki_articles,
)

COUNTS = {"wikitext2": 32, "cmrc2018": 64, "arc_easy": 384}
SALT = "awq-independent-v1:"
WIKI = dict(
    dataset="wikitext",
    split="validation",
    path="wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    url=f"https://huggingface.co/datasets/Salesforce/wikitext/resolve/{DATASETS['wikitext2']['revision']}/wikitext-2-raw-v1/validation-00000-of-00001.parquet",
    sha256="204929b7ff9d6184953f867dedb860e40aa69c078fc1e54b3baaa8fb28511c4c",
    bytes=657209,
)
EXCLUDED = ("evaluation.jsonl", "calibration.jsonl", "awq_validation.jsonl")


def content(row):
    return row.get("context", row.get("text", row.get("question", "")))


def select_rows(candidates, existing, counts=COUNTS):
    ids = {r["id"] for r in existing}
    texts = {text_hash(content(r)) for r in existing}
    titles = {r["title"].strip().casefold() for r in existing if "title" in r}
    selected = []
    for dataset, count in counts.items():
        chosen = []
        for row in sorted(
            (r for r in candidates if r["dataset"] == dataset),
            key=lambda r: hashlib.sha256((SALT + r["id"]).encode()).hexdigest(),
        ):
            digest = text_hash(content(row))
            title = row.get("title", "").strip().casefold()
            if row["id"] in ids or digest in texts or (title and title in titles):
                continue
            chosen.append(row)
            ids.add(row["id"])
            texts.add(digest)
            if title:
                titles.add(title)
            if len(chosen) == count:
                break
        if len(chosen) != count:
            raise ValueError(f"Insufficient independent {dataset}: {len(chosen)} / {count}")
        selected.extend(chosen)
    return selected


def verify(path):
    manifest = json.loads(path.with_suffix(".manifest.json").read_text())
    payload = path.read_bytes()
    assert hashlib.sha256(payload).hexdigest() == manifest["sha256"]
    rows = [json.loads(line) for line in payload.decode().splitlines()]
    assert dict(Counter(r["dataset"] for r in rows)) == COUNTS
    existing = []
    for name, expected in manifest["excluded_files"].items():
        raw = (ROOT / "benchmarks/data" / name).read_bytes()
        assert hashlib.sha256(raw).hexdigest() == expected
        existing.extend(json.loads(line) for line in raw.decode().splitlines())
    # Selector with precisely these candidates must return the exact same set;
    # insufficient counts detect overlaps/duplicate records or malformed tasks.
    assert {r["id"] for r in select_rows(rows, existing)} == {r["id"] for r in rows}
    assert len(rows) == sum(COUNTS.values())
    for row in rows:
        assert row["split"] == (
            "validation"
            if row["dataset"] == "wikitext2"
            else "dev"
            if row["dataset"] == "cmrc2018"
            else "test"
        )
        assert row["license"] == DATASETS[row["dataset"]]["license"]
    return manifest


def build(path, cache, freeze_file):
    from transformers import AutoTokenizer

    freeze = json.loads(freeze_file.read_text())
    assert freeze["complete"] and len(freeze["candidates"]) == 4
    for candidate in freeze["candidates"]:
        file = ROOT / candidate["directory"] / "candidate.json"
        raw = json.loads(file.read_text())
        assert hashlib.sha256(file.read_bytes()).hexdigest() == candidate["manifest_sha256"]
        assert raw["weights_sha256"] == candidate["weights_sha256"]
    sources = [
        s
        for s in SOURCES
        if (s["dataset"], s["split"]) in [("ai2_arc", "test"), ("cmrc2018", "dev")]
    ] + [WIKI]
    paths = {}
    cache.mkdir(parents=True, exist_ok=True)
    for source in sources:
        file = cache / (source["dataset"] + "-" + source["split"] + Path(source["path"]).suffix)
        if not file.exists():
            file.write_bytes(urllib.request.urlopen(source["url"], timeout=90).read())
        assert (
            file.stat().st_size == source["bytes"]
            and hashlib.sha256(file.read_bytes()).hexdigest() == source["sha256"]
        )
        paths[source["dataset"]] = file
    existing = []
    excluded = {}
    for name in EXCLUDED:
        raw = (ROOT / "benchmarks/data" / name).read_bytes()
        excluded[name] = hashlib.sha256(raw).hexdigest()
        existing.extend(json.loads(line) for line in raw.decode().splitlines())
    candidates = wiki_articles(paths["wikitext"], "validation", 8192) + arc_candidates(
        paths["ai2_arc"]
    )
    config = json.loads((ROOT / "benchmarks/awq_config.json").read_text())
    tokenizers = [
        AutoTokenizer.from_pretrained(m["path"], local_files_only=True) for m in config["models"]
    ]
    chinese = []
    for row in cmrc_candidates(paths["cmrc2018"], "dev"):
        if len(row["context"]) > 600:
            continue
        prompt = config["quality"]["cmrc_template"].format(**row)
        if any(
            len(t.encode(prompt, add_special_tokens=False))
            + len(t.encode(row["answers"][0]["text"], add_special_tokens=False))
            > 2048
            for t in tokenizers
        ):
            continue
        chinese.append(row)
    rows = select_rows(candidates + chinese, existing)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(
        "".join(json.dumps(r, ensure_ascii=False, separators=(",", ":")) + "\n" for r in rows)
    )
    manifest = dict(
        collection="awq-independent-v1",
        samples=len(rows),
        counts=COUNTS,
        sha256=hashlib.sha256(path.read_bytes()).hexdigest(),
        bytes=path.stat().st_size,
        datasets=DATASETS,
        sources=sources,
        excluded_files=excluded,
        frozen_candidates=freeze,
        freeze_manifest_sha256=hashlib.sha256(freeze_file.read_bytes()).hexdigest(),
        selection=dict(
            salt=SALT,
            order="ascending SHA256(salt+id); no model output/score used",
            wiki="validation articles >=2048 chars, capped8192; exclude previous Wiki titles",
            cmrc="128..600 char dev context; both model conditional windows fit2048; one question/context",
            arc="384 test questions, original labels/options",
            dedup="Exclude IDs, normalized exact context/text/question and normalized Wiki titles across core eval/calibration and diagnostic holdout",
        ),
        limitations=[
            "Custom subset, not official full benchmark",
            "Exact dedup does not rule out near duplicates or pretraining contamination",
            "Same public dataset families; not out-of-domain validation",
            "No calibration/tuning allowed on this set",
        ],
    )
    path.with_suffix(".manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    verify(path)
    print("Saved independent set:", len(rows), path)


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--output", type=Path, default=ROOT / "benchmarks/data/awq_independent.jsonl")
    p.add_argument("--cache", type=Path, default=Path("/tmp/minivllm-awq-validation/upstream"))
    p.add_argument("--freeze-manifest", type=Path)
    args = p.parse_args()
    if args.freeze_manifest:
        build(args.output, args.cache, args.freeze_manifest)
    else:
        print(json.dumps(verify(args.output)["counts"]))


if __name__ == "__main__":
    main()
