"""Offline fixed-history quality baseline for the current optimized engine.

Both independent loaders run identical tokens and scoring policies. This is
teacher forcing through fixed-chunk paged KV attention, not a generation throughput
benchmark and not CMRC generation EM/F1. Vocabulary projection is tiled.
"""

import argparse
import gc
import hashlib
import json
import math
import sys
from pathlib import Path

import torch

from myvllm import LLM
from myvllm.utils.context import reset_context, set_context
from myvllm.utils.experiment import ROOT, experiment_report, save_report

if str(ROOT) not in sys.path:
    sys.path.insert(0, str(ROOT))


def target_windows(length, window, stride):
    """Yield (begin, end, first target offset); every token after the first once."""
    if window < 2 or not 1 <= stride < window or length < 1:
        raise ValueError("Need length>=1 and 1<=stride<window")
    previous_end = 1
    for begin in range(0, length, stride):
        end = min(begin + window, length)
        first = max(1, previous_end - begin)
        if first < end - begin:
            yield begin, end, first
        previous_end = end
        if end == length:
            return


def candidate_prediction(scores, lengths, normalized=False):
    if len(scores) != len(lengths) or not scores or min(lengths) < 1:
        raise ValueError("Invalid continuation scores")
    values = [s / n if normalized else s for s, n in zip(scores, lengths)]
    return max(range(len(values)), key=values.__getitem__)


def pair_tokens(tokenizer, context, continuation):
    prefix = tokenizer.encode(context, add_special_tokens=False)
    suffix = tokenizer.encode(continuation, add_special_tokens=False)
    if not prefix or not suffix:
        raise ValueError("Empty context or continuation")
    return prefix + suffix, len(prefix)


class PairScorer:
    def __init__(self, engine, reference, logit_batch, atol, rtol, chunk_tokens=128):
        self.engine, self.reference = engine, reference
        self.logit_batch, self.atol, self.rtol = logit_batch, atol, rtol
        self.chunk_tokens = chunk_tokens

    @torch.inference_mode()
    def window(self, tokens, first_target):
        ids = torch.tensor(tokens, device="cuda")
        size = len(tokens)
        try:
            blocks = math.ceil(size / self.engine.config["block_size"])
            if blocks > self.engine.config["max_cached_blocks"]:
                raise RuntimeError("Quality sequence exceeds pinned KV capacity")
            table = torch.arange(blocks, device="cuda", dtype=torch.int32)[None]
            hidden_chunks = []
            for begin in range(0, size, self.chunk_tokens):
                end = min(begin + self.chunk_tokens, size)
                positions = torch.arange(begin, end, device="cuda")
                set_context(
                    True,
                    cu_seqlens_q=torch.tensor([0, end - begin], device="cuda", dtype=torch.int32),
                    max_seqlen_q=end - begin,
                    slot_mapping=positions,
                    context_lens=torch.tensor([end], device="cuda", dtype=torch.int32),
                    block_tables=table,
                    positions=positions,
                )
                cache = self.engine.model_runner.kivi_cache
                if cache is not None:
                    block = self.engine.config["block_size"]
                    writes = [
                        (page, max(0, begin - page * block), min(block, end - page * block))
                        for page in range(begin // block, math.ceil(end / block))
                    ]
                    first = max(0, (end - self.engine.config["kv_cache_residual_tokens"]) // block)
                    protected = set(range(first, math.ceil(end / block)))
                    cache.prepare(writes, set(range(blocks)), protected, positions)
                hidden_chunks.append(self.engine.model_runner.model(ids[begin:end]))
                if cache is not None:
                    first = max(0, (end - self.engine.config["kv_cache_residual_tokens"]) // block)
                    cache.finish(set(range(first, math.ceil(end / block))))
            own = torch.cat(hidden_chunks)
            ref = self.reference.model(ids[None], use_cache=False).last_hidden_state[0]
            result = {
                "tokens": 0,
                "engine_nll_sum": 0.0,
                "reference_nll_sum": 0.0,
                "kl_sum": 0.0,
                "tv_sum": 0.0,
                "argmax_matches": 0,
                "aligned_rows": 0,
                "max_abs_logit_error": 0.0,
            }
            for first in range(first_target, size, self.logit_batch):
                target = torch.arange(first, min(first + self.logit_batch, size), device="cuda")
                # ParallelLMHead's context indices select the corresponding prediction rows.
                set_context(True, logit_indices=target - 1)
                actual = self.engine.model_runner.model.compute_logits(own).float()
                expected = self.reference.lm_head(ref[target - 1]).float()
                a, b = actual.log_softmax(-1), expected.log_softmax(-1)
                labels = ids[target, None]
                result["engine_nll_sum"] -= a.gather(1, labels).double().sum().item()
                result["reference_nll_sum"] -= b.gather(1, labels).double().sum().item()
                probabilities = b.exp()
                # Double reductions avoid negative totals from cancellation; logits/logsoftmax are FP32.
                result["kl_sum"] += (
                    (probabilities.double() * (b - a).double()).sum().clamp_min(0).item()
                )
                result["tv_sum"] += (a.exp() - probabilities).abs().double().sum().item() / 2
                result["argmax_matches"] += (actual.argmax(-1) == expected.argmax(-1)).sum().item()
                error = (actual - expected).abs()
                result["aligned_rows"] += (
                    (error <= self.atol + self.rtol * expected.abs()).all(-1).sum().item()
                )
                result["max_abs_logit_error"] = max(
                    result["max_abs_logit_error"], error.max().item()
                )
                result["tokens"] += len(target)
            return result
        finally:
            reset_context()

    def text(self, tokens, window, stride):
        parts = [
            self.window(tokens[a:b], first)
            for a, b, first in target_windows(len(tokens), window, stride)
        ]
        result = merge_scores(parts)
        if result["tokens"] != len(tokens) - 1:
            raise RuntimeError("Sliding windows missed or double-counted tokens")
        return result


def merge_scores(parts):
    keys = (
        "tokens",
        "engine_nll_sum",
        "reference_nll_sum",
        "kl_sum",
        "tv_sum",
        "argmax_matches",
        "aligned_rows",
    )
    return {
        **{k: sum(p[k] for p in parts) for k in keys},
        "max_abs_logit_error": max((p["max_abs_logit_error"] for p in parts), default=0),
    }


def summarize_scores(parts):
    result = merge_scores(parts)
    count = result["tokens"]
    if not count:
        raise RuntimeError("No quality tokens scored")
    for backend in ("engine", "reference"):
        result[f"{backend}_mean_nll"] = result[f"{backend}_nll_sum"] / count
        result[f"{backend}_perplexity"] = math.exp(result[f"{backend}_mean_nll"])
    result.update(
        mean_kl_reference_to_engine=result["kl_sum"] / count,
        mean_total_variation=result["tv_sum"] / count,
        argmax_agreement=result["argmax_matches"] / count,
        strict_logit_row_fraction=result["aligned_rows"] / count,
        delta_mean_nll=result["engine_mean_nll"] - result["reference_mean_nll"],
    )
    return result


def place_reference(reference):
    """GPU eager math, streaming layers when two full FP32 models exceed VRAM.

    Offload changes placement/copying only, never dtype, attention implementation
    or scoring. This deliberately slow reference is outside performance tests.
    """
    reference.eval()
    required = sum(p.numel() * p.element_size() for p in reference.parameters())
    free, _ = torch.cuda.mem_get_info()
    if required + 768 * 2**20 <= free:
        return reference.cuda(), "all_gpu"
    for name in ("embed_tokens", "norm", "rotary_emb"):
        getattr(reference.model, name).cuda()
    reference.lm_head.cuda()

    def to_gpu(module, args):
        module.cuda()

    def to_cpu(module, args, output):
        module.cpu()

    for layer in reference.model.layers:
        layer.register_forward_pre_hook(to_gpu)
        layer.register_forward_hook(to_cpu)
    return reference, "CPU_layer_storage_GPU_eager_execution"


def evaluate(model, dtype, policy, *, limit=None, evaluation=None):
    from transformers import AutoModelForCausalLM, AutoTokenizer

    from benchmarks.validate_reference import TOLERANCES
    from scripts.prepare_eval_data import verify

    verify(ROOT / "benchmarks/data")
    torch.backends.cuda.matmul.allow_tf32 = False
    torch.manual_seed(42)
    data = evaluation or ROOT / "benchmarks/data/evaluation.jsonl"
    independent = data.resolve() != (ROOT / "benchmarks/data/evaluation.jsonl").resolve()
    if independent:
        from scripts.prepare_awq_independent import verify as verify_independent

        verify_independent(data)
    rows = [json.loads(line) for line in data.read_text().splitlines()]
    if limit is not None:
        rows = [
            row
            for dataset in ("wikitext2", "arc_easy", "cmrc2018")
            for row in [r for r in rows if r["dataset"] == dataset][:limit]
        ]
    tokenizer = AutoTokenizer.from_pretrained(model, local_files_only=True)
    config = policy["engine_config"] | {"model_name_or_path": model, "dtype": dtype}
    wiki, chinese, answers, arc = [], [], [], []
    with LLM(config) as engine:
        reference = AutoModelForCausalLM.from_pretrained(
            model,
            dtype=getattr(torch, dtype),
            attn_implementation="eager",
            local_files_only=True,
        ).eval()
        reference, reference_placement = place_reference(reference)
        scorer = PairScorer(
            engine,
            reference,
            policy["logit_batch"],
            *TOLERANCES[dtype],
            chunk_tokens=policy["engine_config"]["max_prefill_chunk_tokens"],
        )
        for index, row in enumerate(rows):
            if row["task"] == "language_modeling":
                ids = tokenizer.encode(row["text"], add_special_tokens=False)
                wiki.append(
                    {
                        "id": row["id"],
                        "input_tokens": len(ids),
                        **scorer.text(ids, policy["window"], policy["stride"]),
                    }
                )
            elif row["task"] == "extractive_qa":
                ids = tokenizer.encode(row["context"], add_special_tokens=False)
                chinese.append(
                    {
                        "id": row["id"],
                        "input_tokens": len(ids),
                        **scorer.text(ids, policy["window"], policy["stride"]),
                    }
                )
                text = row["answers"][0]["text"]
                tokens, first = pair_tokens(tokenizer, policy["cmrc_template"].format(**row), text)
                if len(tokens) > policy["conditional_max_length"]:
                    raise RuntimeError("CMRC answer exceeded fixed window; no silent truncation")
                answers.append(
                    {"id": row["id"], "answer_text": text, **scorer.window(tokens, first)}
                )
            else:
                options = []
                for label, text in zip(row["choices"]["label"], row["choices"]["text"]):
                    tokens, first = pair_tokens(
                        tokenizer,
                        policy["arc_template"].format(**row),
                        policy["arc_continuation_prefix"] + text,
                    )
                    if len(tokens) > policy["conditional_max_length"]:
                        raise RuntimeError("ARC continuation exceeded fixed window")
                    options.append({"label": label, **scorer.window(tokens, first)})
                lengths = [o["tokens"] for o in options]
                predictions = {}
                for backend in ("engine", "reference"):
                    scores = [-o[f"{backend}_nll_sum"] for o in options]
                    for normalized in (False, True):
                        tag = backend + ("_token_normalized" if normalized else "")
                        predictions[tag] = row["choices"]["label"][
                            candidate_prediction(scores, lengths, normalized)
                        ]
                arc.append(
                    {
                        "id": row["id"],
                        "answer_key": row["answer_key"],
                        "predictions": predictions,
                        "options": options,
                    }
                )
            if index % 16 == 0:
                print(f"quality {Path(model).name}/{dtype}: {index + 1}/{len(rows)}", flush=True)
        memory_profile = dict(engine.model_runner.memory_profile)
        if engine.model_runner.kivi_cache is not None:
            memory_profile["kv_compressed_page_transitions"] = (
                engine.model_runner.kivi_cache.compressed_pages
            )
        runtime_config = dict(engine.config)
        del scorer, reference
        gc.collect()
        torch.cuda.empty_cache()
    summary = {
        "wikitext2": summarize_scores(wiki),
        "cmrc_context": summarize_scores(chinese),
        "cmrc_answer": summarize_scores(answers),
        "arc": {"questions": len(arc)},
    }
    for tag in ("engine", "reference", "engine_token_normalized", "reference_token_normalized"):
        correct = sum(r["predictions"][tag] == r["answer_key"] for r in arc)
        summary["arc"][tag] = {"correct": correct, "accuracy": correct / len(arc)}
    summary["arc"]["raw_prediction_agreement"] = sum(
        r["predictions"]["engine"] == r["predictions"]["reference"] for r in arc
    ) / len(arc)
    return experiment_report(
        {
            "dtype": dtype,
            "sample_limit_per_dataset": limit,
            "memory_profile": memory_profile,
            "summary": summary,
            "per_sample": {
                "wikitext2": wiki,
                "cmrc_context": chinese,
                "cmrc_answer": answers,
                "arc": arc,
            },
        },
        model=model,
        engine_config=runtime_config,
        workload={
            "collection": "awq-independent-v1" if independent else "minivllm-small-v1",
            "evaluation_sha256": hashlib.sha256(data.read_bytes()).hexdigest(),
            "manifest_sha256": hashlib.sha256(
                (
                    data.with_suffix(".manifest.json")
                    if independent
                    else data.parent / "manifest.json"
                ).read_bytes()
            ).hexdigest(),
            "samples": len(rows),
            "policy": policy,
        },
        measurement={
            "teacher_forcing": True,
            "reference": "Transformers eager independent checkpoint loader",
            "reference_placement": reference_placement,
            "engine_path": "optimized fixed-chunk paged KV attention, tiled production LM head",
            "page_mapping": "identity physical blocks; cache writes/reads active; allocator lifecycle separately covered by regressions",
            "reference_path": "full-window eager prefill, identical teacher-forced token history",
            "quality_timing_is_not_performance": True,
            "cmrc_em_f1_measured": False,
        },
    )


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--model", required=True)
    parser.add_argument("--dtype", choices=["float32", "float16", "bfloat16"], required=True)
    parser.add_argument("--config", type=Path, default=ROOT / "benchmarks/baseline_config.json")
    parser.add_argument(
        "--limit", type=int, help="Debug only; never accepted as a complete baseline"
    )
    parser.add_argument("--evaluation", type=Path, help="Optional verified independent collection")
    parser.add_argument("--output", type=Path, required=True)
    args = parser.parse_args()
    if not torch.cuda.is_available():
        raise RuntimeError("Quality evaluation requires CUDA")
    if args.limit is not None and args.limit < 1:
        parser.error("limit must be positive")
    save_report(
        args.output,
        evaluate(
            args.model,
            args.dtype,
            json.loads(args.config.read_text())["quality"],
            limit=args.limit,
            evaluation=args.evaluation,
        ),
    )


if __name__ == "__main__":
    main()
