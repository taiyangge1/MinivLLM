"""Single-image requests with bounded admission, batching and chunked prefill."""

import gc
from dataclasses import replace
from time import perf_counter

import torch
import torch.distributed as dist
from transformers import AutoConfig, GenerationConfig

from myvllm.engine.output import sequence_text
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.multimodal.config import MultimodalConfig
from myvllm.multimodal.inputs import MultimodalRequest, load_processor, processor_inputs
from myvllm.multimodal.runner import MultimodalRunner
from myvllm.sampling_parameters import SamplingParams
from myvllm.utils.context import reset_context


class MultimodalLLM:
    def __init__(self, model, *, trace_callback=None, **options):
        self.settings = MultimodalConfig(model=str(model), **options)
        if not torch.cuda.is_available():
            raise RuntimeError("CUDA is required")
        if dist.is_initialized():
            raise RuntimeError(
                "Close the active text/TP engine before creating a multimodal engine"
            )
        self.closed, self.runner = False, None
        self.requests, self.completed = {}, {}
        c = AutoConfig.from_pretrained(model, local_files_only=True)
        if c.model_type != "qwen3_vl" or c.text_config.model_type != "qwen3_vl_text":
            raise ValueError("Only dense Qwen3-VL checkpoints are supported")
        if c.text_config.rope_scaling.get("mrope_interleaved") is not True:
            raise ValueError("Expected interleaved Qwen3-VL MRoPE")
        self.processor = load_processor(
            model, self.settings.min_image_pixels, self.settings.max_image_pixels
        )
        generation = GenerationConfig.from_pretrained(model, local_files_only=True)
        self.eos = generation.eos_token_id or c.text_config.eos_token_id
        text = c.text_config
        pages = (
            self.settings.max_model_length + self.settings.block_size - 1
        ) // self.settings.block_size
        self.config = self.settings.to_dict() | dict(
            model_name_or_path=str(model),
            world_size=1,
            num_kv_heads=text.num_key_value_heads,
            num_layers=text.num_hidden_layers,
            hidden_size=text.hidden_size,
            head_dim=text.head_dim,
            max_num_batched_tokens=self.settings.token_budget,
            max_cached_blocks=self.settings.max_cached_blocks
            or pages * self.settings.max_num_sequences,
            enable_prefix_caching=False,
        )
        try:
            self.runner = MultimodalRunner.__new__(MultimodalRunner)
            self.runner.__init__(self.config, c)
            self.scheduler = Scheduler(
                self.settings.max_num_sequences,
                self.settings.token_budget,
                self.config["max_cached_blocks"],
                self.settings.block_size,
                self.eos,
                trace_callback=trace_callback,
                enable_chunked_prefill=self.settings.enable_chunked_prefill,
                max_prefill_chunk_tokens=self.settings.max_prefill_chunk_tokens,
                tokenizer=self.processor.tokenizer,
            )
        except Exception:
            self.close()
            raise

    @property
    def active(self):
        """Compatibility with the original batch1 API; use requests for batches."""
        return next((r["seq"] for r in self.requests.values()), None)

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Multimodal engine is closed")

    def add_request(self, request, sampling_params=None):
        self._check_open()
        if self.settings.max_num_sequences == 1 and self.requests:
            raise RuntimeError("Set max_num_sequences>1 for multiple outstanding requests")
        if len(self.requests) + len(self.completed) >= self.settings.max_pending_requests:
            raise RuntimeError("Admission limit reached; consume results or cancel requests")
        if not isinstance(request, MultimodalRequest):
            raise ValueError("Expected MultimodalRequest")
        params = replace(sampling_params or SamplingParams(temperature=0))
        if params.temperature != 0:
            raise ValueError("This milestone validates greedy decoding only")
        vocab = self.runner.hf_config.text_config.vocab_size
        if any(token >= vocab for token in params.stop_token_ids):
            raise ValueError("Stop token ID outside vocabulary")
        if params.max_model_length is None:
            params.max_model_length = self.settings.max_model_length
        elif params.max_model_length > self.settings.max_model_length:
            raise ValueError("Request context limit exceeds engine capacity")
        started = perf_counter()
        inputs = processor_inputs(self.processor, request)
        ids = inputs["input_ids"][0].tolist()
        if len(ids) >= params.max_model_length:
            raise ValueError("Expanded prompt exceeds the request context budget")
        # Validate geometry before admission, even when vision work is deferred.
        from myvllm.multimodal.inputs import image_positions

        geometry = image_positions(
            ids,
            inputs.get("image_grid_thw"),
            image_token_id=self.runner.hf_config.image_token_id,
            vision_start_token_id=self.runner.hf_config.vision_start_token_id,
            merge_size=self.runner.hf_config.vision_config.spatial_merge_size,
        )
        preprocessing_ms = (perf_counter() - started) * 1000
        seq = Sequence(ids, self.settings.block_size, params)
        try:
            state = self.runner.register(
                seq.seq_id,
                inputs,
                eager=self.settings.max_num_sequences == 1,
                geometry=geometry if self.settings.optimize_inputs else None,
            )
            self.scheduler.add_sequence(seq)
        except Exception:
            self.runner.release(seq.seq_id)
            raise
        self.requests[seq.seq_id] = dict(
            seq=seq,
            started=started,
            times=[],
            preprocessing_ms=preprocessing_ms,
            decode_graph_replays=0,
        )
        self.last_stats = state["stats"] | {"preprocessing_ms": preprocessing_ms}
        return seq.seq_id

    def _result(self, row, end):
        seq = row["seq"]
        times = row["times"]
        stats = self.runner.states[seq.seq_id]["stats"]
        return dict(
            request_id=seq.seq_id,
            text=sequence_text(seq, self.processor.tokenizer),
            token_ids=list(seq.completion_token_ids),
            finish_reason=seq.finish_reason,
            stop_reason=seq.stop_reason,
            metrics=stats
            | dict(
                preprocessing_ms=row["preprocessing_ms"],
                end_to_end_seconds=end - row["started"],
                ttft_total_ms=(times[0] - row["started"]) * 1000 if times else None,
                tpot_ms=(times[-1] - times[0]) * 1000 / max(1, len(times) - 1) if times else None,
                peak_allocated_bytes=torch.cuda.max_memory_allocated(),
                graph_replays=row["decode_graph_replays"],
            ),
        )

    def step_batch(self):
        self._check_open()
        if not self.requests:
            raise RuntimeError("No active requests")
        try:
            scheduled, prefill = self.scheduler.schedule()
            if not scheduled:
                # A legacy full-prefill recompute preemption may consume a step.
                return []
            before = self.runner.graph_replays
            kv_state = None
            if self.runner.kivi_cache is not None:
                manager = self.scheduler.block_manager
                kv_state = dict(
                    active=[
                        (s.seq_id, s.num_cached_tokens, list(s.block_table))
                        for s in (*self.scheduler.running, *self.scheduler.waiting)
                        if s.block_table
                    ],
                    live=[
                        b.block_id for b in manager.blocks if b.ref_count or b.cache_key is not None
                    ],
                )
            tokens = self.runner.run(scheduled, prefill, kv_state)
            self.scheduler.postprocess(scheduled, tokens)
            # Sampling copies tokens to CPU through .tolist(), which already
            # completes this stream. Intermediate chunks have no such fence.
            if not self.settings.optimize_inputs or not any(t is not None for t in tokens):
                torch.cuda.synchronize()
            now = perf_counter()
            events = []
            for seq, token in zip(scheduled, tokens):
                row = self.requests[seq.seq_id]
                if token is not None:
                    row["times"].append(now)
                    row["decode_graph_replays"] += self.runner.graph_replays - before
                events.append(
                    dict(
                        request_id=seq.seq_id,
                        token_id=token,
                        finished=seq.is_finished,
                        finish_reason=seq.finish_reason,
                    )
                )
                if seq.is_finished:
                    self.completed[seq.seq_id] = self._result(row, now)
                    self.requests.pop(seq.seq_id)
                    self.runner.release(seq.seq_id)
            return events
        except Exception:
            self.close()
            raise

    def step(self):
        events = self.step_batch()
        return (events[0] if events else None) if self.settings.max_num_sequences == 1 else events

    def pop_result(self, request_id):
        """Consume a completed result; unconsumed results count toward admission."""
        self._check_open()
        if request_id not in self.completed:
            raise KeyError("Request is unfinished, unknown, or its result was consumed")
        return self.completed.pop(request_id)

    def cancel(self, request_id):
        self._check_open()
        row = self.requests.pop(request_id, None)
        if row is None:
            return False
        self.scheduler.cancel(request_id)
        self.completed[request_id] = self._result(row, perf_counter())
        self.runner.release(request_id)
        reset_context()
        return True

    def generate(self, request, sampling_params=None):
        self._check_open()
        if self.requests:
            raise RuntimeError("Use step_batch to advance existing requests")
        started = perf_counter()
        request_id = self.add_request(request, sampling_params)
        torch.cuda.synchronize()
        model_start = perf_counter()
        while request_id in self.requests:
            self.step_batch()
        result = self.pop_result(request_id)
        result["metrics"]["inference_seconds"] = perf_counter() - model_start
        # Compatibility: batch1 has already prepared vision at admission; multi
        # configuration defers it, so this model-only timing is batch1-specific.
        if self.settings.max_num_sequences == 1:
            result["metrics"]["ttft_model_ms"] = (
                result["metrics"]["ttft_total_ms"] - (model_start - started) * 1000
            )
        return result

    def generate_batch(self, requests, sampling_params=None):
        self._check_open()
        if self.requests:
            raise RuntimeError("Use step_batch to advance existing requests")
        requests = list(requests)
        if not requests:
            return []
        params = (
            list(sampling_params)
            if isinstance(sampling_params, (list, tuple))
            else [sampling_params] * len(requests)
        )
        if len(params) != len(requests):
            raise ValueError("One SamplingParams per request required")
        ids = []
        try:
            for request, value in zip(requests, params):
                ids.append(self.add_request(request, value))
            while any(rid in self.requests for rid in ids):
                self.step_batch()
            return [self.pop_result(rid) for rid in ids]
        except Exception:
            if not self.closed:
                for rid in ids:
                    if rid in self.requests:
                        self.cancel(rid)
                    self.completed.pop(rid, None)
            raise

    def cache_stats(self):
        self._check_open()
        return self.runner.vision_cache.stats() | dict(
            vision_forward_calls=self.runner.vision_forward_calls
        )

    def clear_vision_cache(self):
        self._check_open()
        self.runner.vision_cache.clear()

    def close(self):
        if self.closed:
            return
        self.closed = True
        if hasattr(self, "scheduler"):
            for rid in list(self.requests):
                self.scheduler.cancel(rid, reason="shutdown")
        self.requests.clear()
        self.completed.clear()
        if self.runner is not None:
            self.runner.exit()
            self.runner = None
        reset_context()
        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()
