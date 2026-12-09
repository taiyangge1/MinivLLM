"""Download only a fixed tiny set of real photos, never entire dataset shards."""

import argparse
import hashlib
import json
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import requests
from PIL import Image

from myvllm.utils.experiment import ROOT

HERE = Path(__file__).resolve().parent
SOURCES = {
    "coco": "phiyodr/coco2017",
    "ocr": "lmms-lab-encoder/textvqa",
    "vqa": "lmms-lab-encoder/VQAv2",
}


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def fetch_rows(dataset, split, revision, length=50, offset=0):
    response = requests.get(
        "https://datasets-server.huggingface.co/rows",
        params=dict(
            dataset=dataset,
            config="default",
            split=split,
            offset=offset,
            length=length,
            revision=revision,
        ),
        timeout=90,
    )
    response.raise_for_status()
    return response.json()["rows"]


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--expand-evaluation", action="store_true")
    parser.add_argument("--expand-calibration", action="store_true")
    args = parser.parse_args()
    if args.expand_evaluation or args.expand_calibration:
        expand(evaluation=args.expand_evaluation, calibration=args.expand_calibration)
        return
    target = ROOT / "artifacts/multimodal/real_data"
    target.mkdir(parents=True, exist_ok=True)
    published = HERE / "data_real"
    published.mkdir(exist_ok=True)
    if (published / "manifest.json").exists():
        restore_frozen_images()
        verify()
        print("Existing frozen real data verified; no resampling")
        return
    revisions = {}
    for key, repo in SOURCES.items():
        response = requests.get("https://huggingface.co/api/datasets/" + repo, timeout=60)
        response.raise_for_status()
        revisions[key] = response.json()["sha"]
    records = {"calibration": [], "evaluation": []}
    used_images, used_pixels, used_coco = set(), set(), set()
    plans = [
        ("calibration", "coco", "train", 6),
        ("calibration", "ocr", "train", 6),
        ("evaluation", "coco", "validation", 4),
        ("evaluation", "vqa", "validation", 4),
        ("evaluation", "ocr", "validation", 4),
    ]
    for split, task, upstream_split, count in plans:
        found = 0
        for item in fetch_rows(SOURCES[task], upstream_split, revisions[task]):
            row = item["row"]
            image_id = str(row["image_id"])
            coco_id = image_id if task in {"coco", "vqa"} else None
            identity = ("coco" if coco_id else "textvqa", image_id)
            if identity in used_images or (coco_id and coco_id in used_coco):
                continue
            if task == "coco":
                url = row["coco_url"]
                answers = row["captions"]
                prompt = "Describe this image in one sentence."
            else:
                url = row["image"]["src"]
                if f"/--/{revisions[task]}/--/" not in url:
                    raise RuntimeError("Viewer asset revision differs from the pinned repository")
                answers = row["answers"]
                if task == "vqa":
                    answers = [a["answer"] for a in answers]
                prompt = row["question"] + (
                    " Read the text and answer briefly." if task == "ocr" else " Answer briefly."
                )
            name = f"{split}-{task}-{image_id}.jpg"
            path = target / name
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            path.write_bytes(response.content)
            with Image.open(path) as image:
                rgb = image.convert("RGB")
                pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                width, height = rgb.size
            if pixels in used_pixels:
                path.unlink()
                continue
            used_pixels.add(pixels)
            used_images.add(identity)
            if coco_id:
                used_coco.add(coco_id)
            best = max(dict.fromkeys(answers), key=answers.count)
            records[split].append(
                dict(
                    id=f"{task}-{image_id}",
                    task="caption" if task == "coco" else task,
                    text=prompt,
                    image=str(path.relative_to(ROOT)),
                    references=answers,
                    answer=best.strip(),
                    image_sha256=digest(path),
                    pixel_sha256=pixels,
                    width=width,
                    height=height,
                    source=dict(
                        dataset=SOURCES[task],
                        revision=revisions[task],
                        split=upstream_split,
                        row=item["row_idx"],
                        image_id=image_id,
                        question_id=row.get("question_id"),
                        coco_image_id=coco_id,
                        image_url=url.split("?")[0],
                        license_id=row.get("license"),
                    ),
                )
            )
            found += 1
            if found == count:
                break
        if found != count:
            raise RuntimeError(f"Could not obtain {count} unique {task} photos")
    for split, filename in [
        ("calibration", "calibration.jsonl"),
        ("evaluation", "evaluation.jsonl"),
    ]:
        source = ROOT / "benchmarks/data" / filename
        rows = [json.loads(v) for v in source.read_text().splitlines()]
        if split == "calibration":
            selected = rows[:4]
            for row in selected:
                text = " ".join(row["text"].split()[:80])
                records[split].append(
                    dict(
                        id="text-" + row["id"],
                        task="text",
                        image=None,
                        text="Write a short paragraph about this topic: "
                        + text.split(".")[0][:100],
                        answer=text,
                        references=[text],
                        source=dict(
                            file=str(source.relative_to(ROOT)),
                            sha256=digest(source),
                            id=row["id"],
                            split=row["split"],
                        ),
                    )
                )
        else:
            selected = [r for r in rows if r["dataset"] == "arc_easy"][:4]
            for row in selected:
                # The repository uses task-specific fields; preserve original IDs.
                question = row["question"]
                choices = row["choices"]
                if isinstance(choices, dict):
                    labels, values = choices["label"], choices["text"]
                else:
                    labels = [c["label"] for c in choices]
                    values = [c["text"] for c in choices]
                prompt = (
                    question
                    + "\n"
                    + "\n".join(f"{label}. {value}" for label, value in zip(labels, values))
                    + "\nAnswer with the option letter only."
                )
                answer = row.get("answer_key", row.get("answerKey"))
                assert answer in labels
                records[split].append(
                    dict(
                        id="text-" + row["id"],
                        task="text",
                        image=None,
                        text=prompt,
                        answer=answer,
                        references=[answer],
                        source=dict(
                            file=str(source.relative_to(ROOT)),
                            sha256=digest(source),
                            id=row["id"],
                            split=row["split"],
                        ),
                    )
                )
        path = published / (split + ".jsonl")
        path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in records[split]))
    assert len(records["calibration"]) == len(records["evaluation"]) == 16
    manifest = dict(
        schema_version=1,
        selection="First distinct upstream rows, before any model evaluation; 6+6 real training photos and 4 training texts; 4 heldout cases per task",
        datasets={k: dict(repository=v, revision=revisions[k]) for k, v in SOURCES.items()},
        files={split + ".jsonl": digest(published / (split + ".jsonl")) for split in records},
        images={
            r["image"]: r["image_sha256"] for rows in records.values() for r in rows if r["image"]
        },
        calibration_images=12,
        evaluation_images=12,
        calibration_records=16,
        evaluation_records=16,
        overlap_policy="No shared dataset image ID, COCO image ID or decoded RGB hash across any selected image records; no model-score-based selection",
        metrics_scope="Tiny engineering subset only. Caption token overlap/NLL and OCR short-answer reading are not official full CIDEr or document OCR benchmarks.",
    )
    (published / "manifest.json").write_text(
        json.dumps(manifest, ensure_ascii=False, indent=2) + "\n"
    )
    verify()
    print("Prepared 24 real images and 32 total records", flush=True)


def restore_frozen_images():
    """Restore ignored assets from pinned rows without changing the subset.

    Viewer URLs are signed and expire, so obtain fresh URLs from the recorded
    revision/row; never select replacement images or silently overwrite damage.
    """
    base = HERE / "data_real"
    manifest = json.loads((base / "manifest.json").read_text())
    for filename, value in manifest["files"].items():
        if digest(base / filename) != value:
            raise ValueError("Frozen sample file changed")
    groups = {}
    for filename in manifest["files"]:
        for row in map(json.loads, (base / filename).read_text().splitlines()):
            if not row.get("image"):
                continue
            path = ROOT / row["image"]
            if path.exists():
                if digest(path) != row["image_sha256"]:
                    raise ValueError(f"Existing image changed: {path}")
                continue
            source = row["source"]
            if source["dataset"] == SOURCES["coco"]:
                url = source["image_url"]
            else:
                key = (
                    source["dataset"],
                    source["split"],
                    source["revision"],
                    source["row"] // 100 * 100,
                )
                if key not in groups:
                    groups[key] = {
                        r["row_idx"]: r["row"]
                        for r in fetch_rows(*key[:3], length=100, offset=key[3])
                    }
                upstream = groups[key][source["row"]]
                if str(upstream["image_id"]) != source["image_id"]:
                    raise ValueError("Pinned upstream image identity changed")
                url = upstream["image"]["src"]
                if f"/--/{source['revision']}/--/" not in url:
                    raise ValueError("Viewer URL does not match the pinned revision")
            response = requests.get(url, timeout=90)
            response.raise_for_status()
            if hashlib.sha256(response.content).hexdigest() != row["image_sha256"]:
                raise ValueError("Downloaded bytes differ from the frozen image")
            path.parent.mkdir(parents=True, exist_ok=True)
            path.write_bytes(response.content)
            print("Restored", path.relative_to(ROOT), flush=True)


def verify():
    base = HERE / "data_real"
    manifest = json.loads((base / "manifest.json").read_text())
    for path, value in manifest["files"].items():
        assert digest(base / path) == value, path
    for path, value in manifest["images"].items():
        assert digest(ROOT / path) == value, path
    return manifest


def get_retry(url, **kwargs):
    for attempt in range(5):
        try:
            response = requests.get(url, timeout=90, **kwargs)
            response.raise_for_status()
            return response
        except requests.RequestException:
            if attempt == 4:
                raise
            time.sleep(min(2**attempt, 8))


def candidate_rows(dataset, split, revision):
    params = dict(
        dataset=dataset, config="default", split=split, revision=revision, offset=0, length=1
    )
    total = get_retry("https://datasets-server.huggingface.co/rows", params=params).json()[
        "num_rows_total"
    ]
    # Uniform seeded windows across the split, then hash-rank their rows. This
    # is a reproducible window sample, not a claim of a full-dataset estimate.
    seed = int(hashlib.sha256(f"939:{dataset}:{split}".encode()).hexdigest()[:16], 16)
    rng = random.Random(seed)
    windows = sorted(rng.sample(range((total + 99) // 100), min(24, (total + 99) // 100)))

    def fetch(window):
        response = get_retry(
            "https://datasets-server.huggingface.co/rows",
            params=params | dict(offset=window * 100, length=min(100, total - window * 100)),
        )
        return response.json()["rows"]

    with ThreadPoolExecutor(max_workers=6) as pool:
        rows = [row for batch in pool.map(fetch, windows) for row in batch]
    rows.sort(
        key=lambda r: hashlib.sha256(f"939:{dataset}:{split}:{r['row_idx']}".encode()).hexdigest()
    )
    return rows, dict(
        total_rows=total,
        seed=seed,
        window_offsets=[v * 100 for v in windows],
        window_size=100,
        candidate_rows=len(rows),
    )


def expand(*, evaluation=False, calibration=False):
    base = HERE / "data_real"
    previous = json.loads((base / "manifest.json").read_text())
    verify()
    records = {
        name: [json.loads(line) for line in (base / (name + ".jsonl")).read_text().splitlines()]
        for name in ("calibration", "evaluation")
    }
    used_ids = set()
    used_pixels = set()
    for rows in records.values():
        for row in rows:
            if row.get("image"):
                source = row["source"]
                used_ids.add(
                    ("coco" if source.get("coco_image_id") else "textvqa", source["image_id"])
                )
                used_pixels.add(row["pixel_sha256"])
    plans = []
    if evaluation:
        plans.extend(
            [("evaluation", "vqa", "validation", 200), ("evaluation", "ocr", "validation", 200)]
        )
    if calibration:
        plans.extend([("calibration", "coco", "train", 32), ("calibration", "ocr", "train", 32)])
    sampling = dict(previous.get("expanded_sampling", {}))
    for split, task, upstream_split, target in plans:
        selected = [
            r for r in records[split] if r["task"] == ("caption" if task == "coco" else task)
        ]
        if len(selected) >= target:
            continue
        revision = previous["datasets"][task]["revision"]
        candidates, policy = candidate_rows(SOURCES[task], upstream_split, revision)
        sampling[f"{split}/{task}"] = policy
        position = 0
        while len(selected) < target:
            pending = []
            while position < len(candidates) and len(pending) < target - len(selected):
                item = candidates[position]
                position += 1
                row = item["row"]
                image_id = str(row["image_id"])
                identity = ("coco" if task in {"coco", "vqa"} else "textvqa", image_id)
                if identity in used_ids:
                    continue
                used_ids.add(identity)
                url = row["coco_url"] if task == "coco" else row["image"]["src"]
                if task != "coco" and f"/--/{revision}/--/" not in url:
                    raise ValueError("Candidate image URL revision mismatch")
                pending.append((item, url))
            if not pending:
                raise ValueError("Not enough unique pinned candidates")

            def download(pair):
                item, url = pair
                raw = item["row"]
                image_id = str(raw["image_id"])
                path = ROOT / "artifacts/multimodal/real_data" / f"{split}-{task}-{image_id}.jpg"
                if not path.exists():
                    response = get_retry(url)
                    path.write_bytes(response.content)
                with Image.open(path) as image:
                    rgb = image.convert("RGB")
                    pixels = hashlib.sha256(str(rgb.size).encode() + rgb.tobytes()).hexdigest()
                    width, height = rgb.size
                answers = raw["captions"] if task == "coco" else raw["answers"]
                if task == "vqa":
                    answers = [a["answer"] for a in answers]
                if task != "coco" and len(answers) != 10:
                    raise ValueError("Expected all ten official human answers")
                best = max(dict.fromkeys(answers), key=answers.count)
                prompt = (
                    "Describe this image in one sentence."
                    if task == "coco"
                    else raw["question"]
                    + (
                        " Read the text and answer briefly."
                        if task == "ocr"
                        else " Answer briefly."
                    )
                )
                return dict(
                    id=f"{task}-{image_id}",
                    task="caption" if task == "coco" else task,
                    text=prompt,
                    image=str(path.relative_to(ROOT)),
                    references=answers,
                    answer=best.strip(),
                    image_sha256=digest(path),
                    pixel_sha256=pixels,
                    width=width,
                    height=height,
                    answer_type=raw.get("answer_type", "unknown"),
                    question_type=raw.get("question_type", "unknown"),
                    source=dict(
                        dataset=SOURCES[task],
                        revision=revision,
                        split=upstream_split,
                        row=item["row_idx"],
                        image_id=image_id,
                        question_id=raw.get("question_id"),
                        coco_image_id=image_id if task in {"coco", "vqa"} else None,
                        image_url=url.split("?")[0],
                        license_id=raw.get("license"),
                    ),
                )

            with ThreadPoolExecutor(max_workers=8) as pool:
                downloaded = list(pool.map(download, pending))
            for row in downloaded:
                if row["pixel_sha256"] in used_pixels:
                    continue
                used_pixels.add(row["pixel_sha256"])
                records[split].append(row)
                selected.append(row)
            print(split, task, len(selected), "/", target, flush=True)
    # Publish only after all downloads succeeded; existing data remains intact
    # on a network failure. Paths/bytes are pinned in the final manifest.
    for split, rows in records.items():
        (base / (split + ".jsonl")).write_text(
            "".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
        )
    manifest = previous | dict(
        schema_version=2,
        selection="Preserve original cases; expand with seed939 windows across pinned splits, hash-ranked rows, one question per unique image; fixed before scoring",
        expanded_sampling=sampling,
        files={split + ".jsonl": digest(base / (split + ".jsonl")) for split in records},
        images={
            r["image"]: r["image_sha256"]
            for rows in records.values()
            for r in rows
            if r.get("image")
        },
        calibration_images=sum(bool(r.get("image")) for r in records["calibration"]),
        evaluation_images=sum(bool(r.get("image")) for r in records["evaluation"]),
        calibration_records=len(records["calibration"]),
        evaluation_records=len(records["evaluation"]),
        metrics_scope="Official VQA/MMF TextVQA scoring on fixed 200-image engineering subsets; not full validation-set leaderboard scores. COCO/ARC retained as four-case smoke tests.",
    )
    (base / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2) + "\n")
    verify()
    print(
        "Published",
        manifest["evaluation_records"],
        "evaluation",
        manifest["calibration_records"],
        "calibration records",
        flush=True,
    )


if __name__ == "__main__":
    main()
