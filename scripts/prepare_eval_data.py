"""Rebuild or verify a small, pinned, offline evaluation/calibration collection.

Verification uses only the standard library. Rebuilding optionally needs
pyarrow==22.0.0; upstream files stay in an explicit temporary cache directory.
"""

import argparse
import hashlib
import json
import re
import urllib.request
from collections import Counter
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEFAULT_DATA = ROOT / "benchmarks/data"
COLLECTION = "minivllm-small-v1"
RANK_SALT = "minivllm-small-v1:2026"
EXPECTED = {
    "evaluation": {"wikitext2": 32, "arc_easy": 64, "cmrc2018": 32},
    "calibration": {"wikitext2": 16, "cmrc2018": 16},
}
DATASETS = {
    "wikitext2": {
        "name": "WikiText-2 raw v1",
        "creator": "Stephen Merity, Caiming Xiong, James Bradbury, Richard Socher / Salesforce",
        "homepage": "https://huggingface.co/datasets/Salesforce/wikitext",
        "paper": "https://arxiv.org/abs/1609.07843",
        "revision": "b08601e04326c79dfdd32d625aee71d232d685c3",
        "license": "CC-BY-SA-3.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/3.0/",
        "upstream_license_declaration": ["CC-BY-SA-3.0", "GFDL"],
        "config": "wikitext-2-raw-v1",
    },
    "arc_easy": {
        "name": "AI2 ARC-Easy",
        "creator": "Peter Clark et al. / Allen Institute for AI",
        "homepage": "https://huggingface.co/datasets/allenai/ai2_arc",
        "paper": "https://arxiv.org/abs/1803.05457",
        "revision": "210d026faf9955653af8916fad021475a3f00453",
        "license": "CC-BY-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "config": "ARC-Easy",
    },
    "cmrc2018": {
        "name": "CMRC 2018",
        "creator": "Yiming Cui et al. / HIT and iFLYTEK Research",
        "homepage": "https://github.com/ymcui/cmrc2018",
        "paper": "https://aclanthology.org/D19-1600/",
        "revision": "c0eb1b6ba219847457e6af3180da722bbeb656af",
        "license": "CC-BY-SA-4.0",
        "license_url": "https://creativecommons.org/licenses/by-sa/4.0/",
        "config": "squad-style-data",
    },
}
SOURCES = [
    {
        "dataset": "wikitext",
        "split": "test",
        "path": "wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "url": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/test-00000-of-00001.parquet",
        "bytes": 732610,
        "sha256": "5f1bea067869d04849c0f975a2b29c4ff47d867f484f5010ea5e861eab246d91",
    },
    {
        "dataset": "wikitext",
        "split": "train",
        "path": "wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "url": "https://huggingface.co/datasets/Salesforce/wikitext/resolve/b08601e04326c79dfdd32d625aee71d232d685c3/wikitext-2-raw-v1/train-00000-of-00001.parquet",
        "bytes": 6357543,
        "sha256": "e83889baabc497075506f91975be5fac0d45c5290b6b20582c8cd1e853d0c9f7",
    },
    {
        "dataset": "ai2_arc",
        "split": "test",
        "path": "ARC-Easy/test-00000-of-00001.parquet",
        "url": "https://huggingface.co/datasets/allenai/ai2_arc/resolve/210d026faf9955653af8916fad021475a3f00453/ARC-Easy/test-00000-of-00001.parquet",
        "bytes": 346257,
        "sha256": "4160597d618ae851c7eb04e281574f3f654776216ac6b6641588d64527b47177",
    },
    {
        "dataset": "cmrc2018",
        "split": "dev",
        "path": "squad-style-data/cmrc2018_dev.json",
        "url": "https://raw.githubusercontent.com/ymcui/cmrc2018/c0eb1b6ba219847457e6af3180da722bbeb656af/squad-style-data/cmrc2018_dev.json",
        "bytes": 3299139,
        "sha256": "e9ff74231f05c230c6fa88b84441ee334d97234cbb610991cd94b82db00c7f1f",
    },
    {
        "dataset": "cmrc2018",
        "split": "train",
        "path": "squad-style-data/cmrc2018_train.json",
        "url": "https://raw.githubusercontent.com/ymcui/cmrc2018/c0eb1b6ba219847457e6af3180da722bbeb656af/squad-style-data/cmrc2018_train.json",
        "bytes": 7408757,
        "sha256": "5497aa2f81908e31d6b0e27d99b1f90ab63a8f58fa92fffe5d17cf62eba0c212",
    },
]


def sha256(content):
    return hashlib.sha256(content).hexdigest()


def text_hash(text):
    return sha256(" ".join(text.split()).encode("utf-8"))


def rank(row):
    return sha256(f"{RANK_SALT}:{row['id']}".encode("utf-8"))


def record(dataset, split, source_id, source_index, **fields):
    return {
        "id": f"{dataset}:{split}:{source_id}",
        "dataset": dataset,
        "split": split,
        "source_id": str(source_id),
        "source_index": source_index,
        "license": DATASETS[dataset]["license"],
        **fields,
    }


def select(candidates, count, seen):
    selected = []
    for row in sorted(candidates, key=rank):
        fingerprint = text_hash(row.get("context", row.get("text", row.get("question", ""))))
        if fingerprint in seen:
            continue
        seen.add(fingerprint)
        selected.append(row)
        if len(selected) == count:
            return selected
    raise ValueError(f"Only {len(selected)} distinct candidates available for count={count}")


def source_paths(cache):
    paths = {}
    for source in SOURCES:
        suffix = Path(source["path"]).suffix
        path = cache / f"{source['dataset']}-{source['split']}{suffix}"
        if not path.exists():
            with urllib.request.urlopen(source["url"], timeout=90) as response:
                content = response.read()
            if sha256(content) != source["sha256"]:
                raise ValueError(f"Upstream file hash mismatch: {source['url']}")
            path.write_bytes(content)
        if path.stat().st_size != source["bytes"] or sha256(path.read_bytes()) != source["sha256"]:
            raise ValueError(f"Cached source has changed: {path}")
        paths[source["dataset"], source["split"]] = path
    return paths


def wiki_articles(path, split, cap):
    import pyarrow.parquet as pq

    articles, current = [], None
    rows = pq.read_table(path, columns=["text"]).to_pylist()
    for index, item in enumerate(rows):
        text = item["text"]
        if re.match(r"^\s*=\s+[^=].*?\s+=\s*$", text):
            if current is not None:
                articles.append(current)
            current = {"start": index, "title": text.strip(), "rows": []}
        if current is not None:
            current["rows"].append((index, text))
    if current is not None:
        articles.append(current)
    result = []
    for article in articles:
        raw = "".join(text for _, text in article["rows"]).strip()
        if len(raw) < 2048:
            continue
        result.append(
            record(
                "wikitext2",
                split,
                f"article-row-{article['start']}",
                article["start"],
                task="language_modeling",
                language="en",
                text=raw[:cap],
                title=article["title"],
                source_end_row=article["rows"][-1][0],
                original_characters=len(raw),
                retained_characters=min(len(raw), cap),
                truncated=len(raw) > cap,
                length_bucket="medium" if len(raw) < 8192 else "long",
            )
        )
    return result


def cmrc_candidates(path, split, calibration=False):
    data = json.loads(path.read_text(encoding="utf-8"))["data"]
    result = []
    for article_index, article in enumerate(data):
        for paragraph_index, paragraph in enumerate(article["paragraphs"]):
            context = paragraph["context"]
            if not 128 <= len(context) <= 4096:
                continue
            index = {"article": article_index, "paragraph": paragraph_index}
            if calibration:
                result.append(
                    record(
                        "cmrc2018",
                        split,
                        paragraph["id"],
                        index,
                        task="language_modeling",
                        language="zh",
                        text=context,
                    )
                )
                continue
            for qa_index, qa in enumerate(paragraph["qas"]):
                answers = qa["answers"]
                if not answers or not all(
                    context[a["answer_start"] : a["answer_start"] + len(a["text"])] == a["text"]
                    for a in answers
                ):
                    continue
                result.append(
                    record(
                        "cmrc2018",
                        split,
                        qa["id"],
                        index | {"qa": qa_index},
                        task="extractive_qa",
                        language="zh",
                        context=context,
                        paragraph_id=paragraph["id"],
                        question=qa["question"],
                        answers=answers,
                    )
                )
    return result


def arc_candidates(path):
    import pyarrow.parquet as pq

    result = []
    for index, row in enumerate(pq.read_table(path).to_pylist()):
        result.append(
            record(
                "arc_easy",
                "test",
                row["id"],
                index,
                task="multiple_choice",
                language="en",
                question=row["question"],
                choices=row["choices"],
                answer_key=row["answerKey"],
            )
        )
    return result


def json_bytes(value):
    return (json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False) + "\n").encode("utf-8")


def rebuild(destination, cache):
    try:
        import pyarrow  # noqa: F401
    except ImportError as exc:
        raise RuntimeError(
            "Rebuild requires pyarrow: uv run --with pyarrow==22.0.0 python scripts/prepare_eval_data.py --rebuild"
        ) from exc
    cache.mkdir(parents=True, exist_ok=True)
    paths = source_paths(cache)
    seen = set()
    evaluation, calibration = [], []
    for split, cap, count, output in (
        ("test", 8192, 16, evaluation),
        ("train", 4096, 8, calibration),
    ):
        candidates = wiki_articles(paths["wikitext", split], split, cap)
        # Evaluation is selected first, so its content is excluded from calibration.
        for bucket in ("medium", "long"):
            output.extend(
                select([r for r in candidates if r["length_bucket"] == bucket], count, seen)
            )
        if split == "test":
            evaluation.extend(select(arc_candidates(paths["ai2_arc", "test"]), 64, seen))
            evaluation.extend(select(cmrc_candidates(paths["cmrc2018", "dev"], "dev"), 32, seen))
    calibration.extend(select(cmrc_candidates(paths["cmrc2018", "train"], "train", True), 16, seen))
    files = {}
    for role, rows in (("evaluation", evaluation), ("calibration", calibration)):
        content = b"".join(
            (
                json.dumps(row, ensure_ascii=False, separators=(",", ":"), allow_nan=False) + "\n"
            ).encode("utf-8")
            for row in rows
        )
        name = role + ".jsonl"
        files[name] = {
            "role": role,
            "records": len(rows),
            "bytes": len(content),
            "sha256": sha256(content),
            "dataset_counts": dict(Counter(r["dataset"] for r in rows)),
        }
        destination.mkdir(parents=True, exist_ok=True)
        (destination / name).write_bytes(content)
    manifest = {
        "schema_version": 1,
        "collection": COLLECTION,
        "datasets": DATASETS,
        "sources": SOURCES,
        "files": files,
        "selection": {
            "ranking": "ascending SHA256(salt + ':' + record ID)",
            "salt": RANK_SALT,
            "wiki": "top-level article rows joined verbatim, outer whitespace stripped; 16 medium/16 long eval articles capped at 8192 chars, 8/8 calibration capped at 4096 chars",
            "cmrc": "128..4096 char contexts, valid answer spans, at most one question per normalized context; 32 dev questions / 16 train contexts without labels",
            "arc": "64 test questions, original labels/options preserved",
            "deduplication": "whitespace-normalized context/text/question SHA256; evaluation selected before calibration; exact content overlap excluded",
            "expected_counts": EXPECTED,
        },
        "limitations": [
            "Custom fixed subset, not official full-dataset benchmark scores",
            "Calibration is from train; it must not use evaluation labels/results for tuning",
            "Exact content dedup does not guarantee no near-duplicate passages or no model pretraining contamination",
            "Perplexity windows, tokenization, prompt template and task scoring must be fixed by the evaluator",
            "Wiki text is truncated by characters; use sliding token windows for language-model evaluation",
        ],
    }
    (destination / "manifest.json").write_bytes(json_bytes(manifest))
    return verify(destination)


def verify(directory):
    manifest = json.loads((directory / "manifest.json").read_text(encoding="utf-8"))
    if (
        manifest["collection"] != COLLECTION
        or manifest["datasets"] != DATASETS
        or manifest["sources"] != SOURCES
    ):
        raise ValueError("Collection or upstream provenance differs from pinned definition")
    if set(manifest["files"]) != {"evaluation.jsonl", "calibration.jsonl"}:
        raise ValueError("Collection must contain exactly two data files")
    seen_ids, seen_content = set(), set()
    summary = {}
    for name in ("evaluation.jsonl", "calibration.jsonl"):
        file = manifest["files"][name]
        role = name.removesuffix(".jsonl")
        content = (directory / name).read_bytes()
        if sha256(content) != file["sha256"] or len(content) != file["bytes"]:
            raise ValueError(f"Collection file integrity failure: {name}")
        rows = [json.loads(line) for line in content.decode("utf-8").splitlines()]
        counts = dict(Counter(row["dataset"] for row in rows))
        if (
            counts != EXPECTED[role]
            or len(rows) != file["records"]
            or file["dataset_counts"] != counts
            or file["role"] != role
        ):
            raise ValueError(f"Collection counts or role mismatch: {name}")
        for row in rows:
            dataset = row["dataset"]
            if row["license"] != DATASETS[dataset]["license"]:
                raise ValueError(f"License mismatch: {row['id']}")
            allowed = (
                {"train"}
                if role == "calibration"
                else {"dev"}
                if dataset == "cmrc2018"
                else {"test"}
            )
            if row["split"] not in allowed:
                raise ValueError(f"Wrong source split: {row['id']}")
            if row["id"] != f"{dataset}:{row['split']}:{row['source_id']}" or row["id"] in seen_ids:
                raise ValueError("Duplicate or malformed sample ID")
            seen_ids.add(row["id"])
            text = row.get("context", row.get("text", row.get("question", "")))
            fingerprint = text_hash(text)
            if not text.strip() or fingerprint in seen_content:
                raise ValueError("Empty or overlapping sample content")
            seen_content.add(fingerprint)
            if row["task"] == "multiple_choice":
                labels, choices = row["choices"]["label"], row["choices"]["text"]
                if (
                    len(labels) != len(choices)
                    or len(set(labels)) != len(labels)
                    or len(labels) < 2
                    or row["answer_key"] not in labels
                ):
                    raise ValueError("Invalid choice labels or answer key")
            elif row["task"] == "extractive_qa":
                if not row["answers"] or not all(
                    row["context"][a["answer_start"] : a["answer_start"] + len(a["text"])]
                    == a["text"]
                    for a in row["answers"]
                ):
                    raise ValueError("Invalid answer span")
            elif row["task"] != "language_modeling":
                raise ValueError("Unsupported task")
            if role == "calibration" and row["task"] != "language_modeling":
                raise ValueError("Calibration must contain unlabeled text only")
        summary[role] = {"records": len(rows), "bytes": len(content), "datasets": counts}
    return summary


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--data-dir", type=Path, default=DEFAULT_DATA)
    parser.add_argument("--cache-dir", type=Path, default=Path("/tmp/minivllm-eval-source"))
    parser.add_argument(
        "--rebuild",
        action="store_true",
        help="Download pinned source files and recreate the same subsets",
    )
    args = parser.parse_args()
    summary = rebuild(args.data_dir, args.cache_dir) if args.rebuild else verify(args.data_dir)
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
