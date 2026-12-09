"""Build frozen long-form requests from existing real images and WikiText articles.

No download, no answer text in prompts, and no repeated sky/road filler. Article
packets and image questions are independent subtasks, not document-image pairs.
"""

import hashlib
import json
from pathlib import Path

from benchmarks.multimodal.run_quantization import request, rows
from myvllm.multimodal.inputs import load_processor, processor_inputs
from myvllm.utils.experiment import ROOT

HERE = Path(__file__).parent / "data_capacity"


def sha(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def build():
    tokenizer_processor = load_processor(ROOT / "artifacts/models/Qwen3-VL-2B-Instruct")
    tokenizer = tokenizer_processor.tokenizer
    text_path = ROOT / "benchmarks/data/evaluation.jsonl"
    documents = [json.loads(line) for line in text_path.read_text().splitlines()]
    documents = [r for r in documents if r["dataset"] == "wikitext2"]
    assert len(documents) == 32
    real = rows()
    images = [
        r
        for task, count in [("caption", 4), ("vqa", 14), ("ocr", 14)]
        for r in [x for x in real if x["task"] == task][:count]
    ]
    assert len(images) == 32
    profiles = {p: [] for p in ["1024", "4096", "7168", "heterogeneous", "32768"]}
    for slot in range(32):
        packet = "\n\n".join(
            f"EXCERPT {j + 1}: {documents[(slot + j) % 32]['title']}\n{documents[(slot + j) % 32]['text']}"
            for j in range(32)
        )
        packet_ids = tokenizer.encode(packet, add_special_tokens=False)
        for image in [False, True]:
            idx = slot * 2 + int(image)
            source = images[slot] if image else None
            instruction = (
                (
                    "Inspect the image. First answer this question briefly: "
                    + source["text"]
                    + "\nThen describe visible evidence, layout, objects and any readable text. Clearly label uncertain details. "
                    if image
                    else ""
                )
                + "Summarize the supplied encyclopedia excerpts, identify their main facts and compare their themes. The excerpts and image, if present, are independent tasks; do not invent a connection. Use headings and write roughly 300 to 400 English words in total."
            )
            suffix = "\n[Source packet may end mid-excerpt.]\nTASK:\n" + instruction
            original = dict(
                id=f"capacity-{idx:03d}",
                task="image_report" if image else "document_summary",
                image=source["image"] if image else None,
                source_image_id=source["id"] if image else None,
                article_start=documents[slot]["id"],
                text="Source excerpts:\n" + suffix,
            )
            base = processor_inputs(tokenizer_processor, request(original))["input_ids"].numel()
            for profile in profiles:
                target = (
                    [1024, 2048, 4096, 7168, 7168, 4096, 2048, 1024][idx % 8]
                    if profile == "heterogeneous"
                    else int(profile)
                )
                count = target - base
                candidate = dict(original, id=f"{profile}/{original['id']}", target_tokens=target)
                for _ in range(10):
                    candidate["text"] = (
                        "Source excerpts:\n" + tokenizer.decode(packet_ids[:count]) + suffix
                    )
                    actual = processor_inputs(tokenizer_processor, request(candidate))[
                        "input_ids"
                    ].numel()
                    if abs(actual - target) <= 8:
                        break
                    count += target - actual
                assert abs(actual - target) <= 8 and actual + 768 < (
                    34816 if profile == "32768" else 8192
                ), (target, actual)
                candidate.update(
                    prompt_tokens=actual,
                    source_packet_tokens=count,
                    source_packet_sha256=hashlib.sha256(
                        tokenizer.decode(packet_ids[:count]).encode()
                    ).hexdigest(),
                )
                profiles[profile].append(candidate)
        print("PREPARED", slot + 1, "/32 document-image pairs", flush=True)
    assert all(len(v) == 64 and sum(bool(r["image"]) for r in v) == 32 for v in profiles.values())
    result = dict(
        protocol="capacity-longform-v1",
        profiles=profiles,
        distinct_requests_per_profile=64,
        unique_wikitext_articles=32,
        unique_real_image_requests=32,
        source_files={
            str(p.relative_to(ROOT)): sha(p)
            for p in [text_path, Path(__file__), Path(__file__).parent / "data_real/manifest.json"]
        },
        image_sources=[
            dict(id=r["id"], image=r["image"], image_sha256=r["image_sha256"], source=r["source"])
            for r in images
        ],
        documents=[
            {k: d[k] for k in ["id", "dataset", "source_id", "license", "title"]} for d in documents
        ],
        notes=[
            "Compound document/image tasks; sources are not semantically paired.",
            "Source packets contain rotating real retained WikiText articles, clipped to a token budget.",
            "No automatic long-form quality claim; fixed-output throughput separate from normal-EOS samples.",
        ],
    )
    result["prepared_sha256"] = hashlib.sha256(
        json.dumps(profiles, sort_keys=True, ensure_ascii=False).encode()
    ).hexdigest()
    HERE.mkdir(exist_ok=True)
    (HERE / "manifest.json").write_text(json.dumps(result, ensure_ascii=False, indent=2) + "\n")
    print("SAVED", HERE / "manifest.json", flush=True)


if __name__ == "__main__":
    build()
