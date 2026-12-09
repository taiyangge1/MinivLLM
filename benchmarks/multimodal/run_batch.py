"""Separate batching/chunking/cache evaluation against frozen HF SDPA rows.

Each variant runs in its own process. Cache-warm measurements explicitly reuse
images; they are not a claim about cold unique-image traffic or production QPS.
"""

import argparse
import importlib.metadata
import json
import statistics
import time
from pathlib import Path

import torch
from safetensors.torch import load_file

from benchmarks.multimodal.run import cases, errors, request, sha
from myvllm import SamplingParams
from myvllm.multimodal import MultimodalLLM
from myvllm.utils.context import get_context
from myvllm.utils.experiment import ROOT, experiment_report, save_report

HERE = Path(__file__).resolve().parent


def fixed_history(engine, inputs, refs, policy):
    """Commit the same HF-selected history, including intermediate chunk checks."""
    captures, checked = {}, set()
    chunks, mixed, split_visual_chunks = 0, 0, 0
    identities = {}
    original_run = engine.runner.run
    original_prepare = engine.runner.prepare_prefill
    original_sampler = engine.runner.sampler
    runner = engine.runner
    ready = []

    def prepare(seqs):
        nonlocal chunks, mixed, split_visual_chunks
        ids = original_prepare(seqs)
        chunks += 1
        mixed += int(any(not s.needs_prefill for s in seqs))
        context = get_context()
        expected_positions, expected_indices, expected_deep = [], [], [[], [], []]
        offset = 0
        for seq in seqs:
            ref = identities[seq.seq_id]
            start, end = seq.num_cached_tokens, seq.num_cached_tokens + seq.num_scheduled_tokens
            p = ref["positions"][:, start : min(end, seq.num_prompt_tokens)]
            if end > seq.num_prompt_tokens:
                tail = torch.arange(max(start, seq.num_prompt_tokens), end) + ref["delta"].item()
                p = torch.cat([p, tail.expand(3, -1)], dim=1)
            expected_positions.append(p)
            # Independent HF embedding trace locates the visual token span via
            # the fixture's full positions and the actual processor placeholders.
            state = engine.runner.states[seq.seq_id]
            payload = state["payload"]
            if seq.seq_id not in checked:
                assert torch.equal(payload["positions"].cpu(), ref["positions"])
                if "image_embeds" in ref:
                    assert torch.equal(payload["image_embeds"].cpu(), ref["image_embeds"])
                    for i, feature in enumerate(payload["deepstack"]):
                        assert torch.equal(feature.cpu(), ref[f"deepstack_{i}"])
                checked.add(seq.seq_id)
            if "image_embeds" in ref:
                first = payload["image_start"]
                count = ref["image_embeds"].shape[0]
                left, right = max(start, first), min(end, first + count)
                if left < right:
                    split_visual_chunks += int(left > first or right < first + count)
                    expected_indices.append(
                        torch.arange(offset + left - start, offset + right - start)
                    )
                    for i, values in enumerate(expected_deep):
                        values.append(ref[f"deepstack_{i}"][left - first : right - first])
            offset += seq.num_scheduled_tokens
        assert torch.equal(context.positions.cpu(), torch.cat(expected_positions, dim=1))
        batch = engine.runner.batch_prepared
        if expected_indices:
            assert torch.equal(batch["visual_indices"].cpu(), torch.cat(expected_indices))
            for actual, values in zip(batch["deepstack"], expected_deep):
                assert torch.equal(actual.cpu(), torch.cat(values))
        else:
            assert batch["deepstack"] is None and batch["visual_indices"] is None
        return ids

    def run(seqs, is_prefill, *args, **kwargs):
        ready[:] = [s for s in seqs if s.num_cached_tokens + s.num_scheduled_tokens == len(s)]
        return original_run(seqs, is_prefill, *args, **kwargs)

    def sampler(logits, temperatures, **kwargs):
        selected = []
        for seq, row in zip(ready, logits):
            i = seq.num_completion_tokens
            ref = identities[seq.seq_id]["logits"][i]
            metric = errors(row, ref)
            metric["argmax_equal"] = int(row.argmax()) == int(ref.argmax())
            captures.setdefault(seq.seq_id, []).append(metric)
            # Keep failed numeric gates in the report; do not erase the rest
            # of the matrix or silently widen the frozen budget.
            metric["within_budget"] = metric["relative_l2"] <= policy["relative_l2_budget"]
            assert metric["argmax_equal"], (seq.seq_id, i, metric)
            selected.append(int(ref.argmax()))
        return torch.tensor(selected, device=logits.device)

    engine.runner.run = run
    engine.runner.prepare_prefill = prepare
    engine.runner.sampler = sampler
    results = []
    try:
        groups = (
            [[i] for i in range(len(inputs))]
            if engine.settings.max_num_sequences == 1
            else [list(range(len(inputs)))]
        )
        for group in groups:
            ids = []
            for i in group:
                rid = engine.add_request(
                    inputs[i],
                    SamplingParams(
                        temperature=0, max_tokens=policy["fixed_history_rows"], ignore_eos=True
                    ),
                )
                identities[rid] = refs[i]
                ids.append(rid)
            while engine.requests:
                engine.step_batch()
            for i, rid in zip(group, ids):
                engine.pop_result(rid)
                assert len(captures[rid]) == policy["fixed_history_rows"]
                results.append(dict(id=cases()[i]["id"], logits=captures[rid]))
    finally:
        runner.run = original_run
        runner.prepare_prefill = original_prepare
        runner.sampler = original_sampler
    return dict(
        strict_logits_passed=all(x["within_budget"] for r in results for x in r["logits"]),
        positions_features_and_argmax_passed=True,
        results=results,
        prefill_batches_checked=chunks,
        mixed_batches_checked=mixed,
        split_visual_chunks_checked=split_visual_chunks,
    )


def reference_bundle(policy, reference_dir=None):
    if reference_dir is None:
        path = ROOT / policy["hf_reference_report"]
        return json.loads(path.read_text()), path
    path = reference_dir / "reference.json"
    fresh = json.loads(path.read_text())
    assert fresh["metadata"]["model"]["revision"] == policy["revision"]
    assert fresh["measurement"]["policy"]["reference"]["text_attention"] == "sdpa"
    assert fresh["workload"]["manifest_sha256"] == sha(HERE / "data/manifest.json")
    return dict(
        official_download=dict(revision=policy["revision"]),
        raw_runs=dict(reference=fresh),
        reference_artifacts=[
            dict(
                path=str((reference_dir / (r["id"] + "-reference.safetensors")).resolve()),
                sha256=r["reference_file_sha256"],
            )
            for r in fresh["results"]
        ],
    ), path


def evaluate(policy, variant, reference_dir=None):
    reference, reference_path = reference_bundle(policy, reference_dir)
    assert reference["official_download"]["revision"] == policy["revision"]
    ref_rows = reference["raw_runs"]["reference"]["results"]
    assert [r["id"] for r in ref_rows] == [r["id"] for r in cases()]
    refs = []
    for row in cases():
        identity = next(
            x
            for x in reference["reference_artifacts"]
            if x["path"].endswith("/" + row["id"] + "-reference.safetensors")
        )
        path = ROOT / identity["path"]
        assert sha(path) == identity["sha256"]
        refs.append(load_file(path))
    options = (
        dict(vision_patch_backend="gemv", optimize_inputs=False)
        | policy["base_engine"]
        | policy["variants"][variant]
    )
    inputs = [request(row) for row in cases()]
    with MultimodalLLM(ROOT / policy["model"], **options) as engine:
        checked = fixed_history(engine, inputs, refs, policy)
        engine.clear_vision_cache()
        trials = []
        for iteration in range(policy["warmup_runs"] + policy["repeats"]):
            if variant.endswith("cold_cache"):
                engine.clear_vision_cache()
            before = engine.cache_stats()
            replays = engine.runner.graph_replays
            torch.cuda.synchronize()
            torch.cuda.reset_peak_memory_stats()
            started = time.perf_counter()
            params = SamplingParams(
                temperature=0, max_tokens=policy["generation_tokens"], ignore_eos=True
            )
            if engine.settings.max_num_sequences == 1:
                outputs = [engine.generate(r, params) for r in inputs]
            else:
                outputs = engine.generate_batch(inputs, params)
            torch.cuda.synchronize()
            seconds = time.perf_counter() - started
            for row, result in zip(ref_rows, outputs):
                assert len(result["token_ids"]) == policy["generation_tokens"]
                assert result["token_ids"] == row["generation_tokens"], (
                    variant,
                    row["id"],
                    result["text"],
                )
            after = engine.cache_stats()
            record = dict(
                seconds=seconds,
                generated_tokens=sum(len(r["token_ids"]) for r in outputs),
                outputs=outputs,
                peak_allocated_bytes=max(
                    torch.cuda.max_memory_allocated(),
                    *[r["metrics"]["vision_peak_allocated_bytes"] for r in outputs],
                ),
                cache_before=before,
                cache_after=after,
                vision_forward_calls=after["vision_forward_calls"] - before["vision_forward_calls"],
                cache_hits=after["hits"] - before["hits"],
                graph_replays=engine.runner.graph_replays - replays,
            )
            record["tokens_per_second"] = record["generated_tokens"] / seconds
            assert not engine.runner.states and not engine.requests and not engine.completed
            assert all(b.ref_count == 0 for b in engine.scheduler.block_manager.blocks)
            if variant.endswith("warm_cache"):
                if iteration >= policy["warmup_runs"]:
                    assert record["cache_hits"] == 4 and record["vision_forward_calls"] == 0
            elif "uncached" in variant or variant.endswith("cold_cache"):
                assert record["vision_forward_calls"] == 4
            if iteration >= policy["warmup_runs"]:
                trials.append(record)
        return dict(
            variant=variant,
            validation=checked,
            trials=trials,
            median_seconds=statistics.median(t["seconds"] for t in trials),
            median_tokens_per_second=statistics.median(t["tokens_per_second"] for t in trials),
            peak_allocated_bytes=max(t["peak_allocated_bytes"] for t in trials),
            memory_profile=engine.runner.memory_profile,
            graph_batch_counts=engine.runner.graph_batch_counts,
            config=engine.config,
            reference_report_sha256=sha(reference_path),
            fixture_manifest_sha256=sha(HERE / "data/manifest.json"),
            policy_sha256=sha(HERE / "batch_config.json"),
        )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--variant", required=True)
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument(
        "--reference-dir",
        type=Path,
        help="Use a freshly generated HF reference.json and tensors without editing frozen reports",
    )
    args = parser.parse_args()
    policy = json.loads((HERE / "batch_config.json").read_text())
    if args.variant not in policy["variants"]:
        parser.error("Unknown variant")
    torch.manual_seed(42)
    torch.backends.cuda.matmul.allow_tf32 = False
    result = evaluate(policy, args.variant, args.reference_dir)
    report = experiment_report(
        result,
        model=ROOT / policy["model"],
        engine_config=result["config"],
        workload=dict(
            protocol=policy["protocol"],
            synthetic_engineering_only=True,
            policy_sha256=result["policy_sha256"],
        ),
        measurement=dict(
            warmup_runs=policy["warmup_runs"],
            repeats=policy["repeats"],
            timing="Synchronized full API incl processor/vision/prefill/decode/completed CPU outputs; sequential admission",
            gpu_clocks_locked=False,
            cache_warm_variant="Repeated same images; processor and text KV recomputed; not cold unique-image performance",
        ),
    )
    report["metadata"]["multimodal_packages"] = {
        name: importlib.metadata.version(name) for name in ("Pillow", "torchvision", "accelerate")
    }
    frozen, _ = reference_bundle(policy, args.reference_dir)
    assert (
        report["metadata"]["model"]["weight_manifest_sha256"]
        == frozen["raw_runs"]["reference"]["metadata"]["model"]["weight_manifest_sha256"]
    )
    args.output.parent.mkdir(parents=True, exist_ok=True)
    save_report(args.output, report)
    print(
        args.variant,
        "STRICT_LOGITS_PASS"
        if result["validation"]["strict_logits_passed"]
        else "STRICT_LOGITS_FAIL",
        result["median_seconds"],
        result["median_tokens_per_second"],
        flush=True,
    )


if __name__ == "__main__":
    main()
