"""Synchronous offline generation. Use as a context manager to release GPU/IPC state."""

import atexit
import socket
import warnings
from dataclasses import replace
from typing import TypedDict
from uuid import uuid4

import torch
import torch.distributed as dist
import torch.multiprocessing as mp
from transformers import AutoTokenizer

from myvllm.config import resolve_model_config
from myvllm.engine.model_runner import ModelRunner
from myvllm.engine.output import sequence_text
from myvllm.engine.scheduler import Scheduler
from myvllm.engine.sequence import Sequence
from myvllm.sampling_parameters import SamplingParams


class GenerationOutput(TypedDict):
    text: list[str]
    token_ids: list[list[int]]
    finish_reasons: list[str]
    stop_reasons: list[str | int | None]


def worker_process(config, rank, event):
    runner = None
    try:
        runner = ModelRunner(config, rank, event)
        runner.loop()
    finally:
        if runner is not None:
            runner.exit()


class LLMEngine:
    def __init__(self, config: dict, *, trace_callback=None):
        self.closed = False
        self.model_runner = None
        self.processes, self.events = [], []
        self.config = resolve_model_config(config)
        config = self.config
        if not torch.cuda.is_available() or torch.cuda.device_count() < config["world_size"]:
            raise RuntimeError("Not enough CUDA devices for world_size")
        if dist.is_initialized():
            raise RuntimeError(
                "An existing process group is active; close it before creating this engine"
            )
        if (
            not config["enable_chunked_prefill"]
            and config["max_model_length"] > config["max_num_batched_tokens"]
        ):
            raise ValueError(
                "Without chunked prefill, max_num_batched_tokens must cover max_model_length for recomputation"
            )
        self.tokenizer = AutoTokenizer.from_pretrained(config["model_name_or_path"])
        if config.get("eos") is None:
            config["eos"] = self.tokenizer.eos_token_id
        # Unique names avoid attaching to or unlinking another engine's memory.
        config["shm_name"] = f"myvllm_{uuid4().hex}"
        config.setdefault("shm_bytes", 16 * 2**20)
        if "init_method" not in config:
            with socket.socket() as sock:
                sock.bind(("127.0.0.1", 0))
                config["init_method"] = f"tcp://127.0.0.1:{sock.getsockname()[1]}"
        ctx = mp.get_context("spawn")
        try:
            for rank in range(1, config["world_size"]):
                event = ctx.Event()
                process = ctx.Process(target=worker_process, args=(config, rank, event))
                process.start()
                self.events.append(event)
                self.processes.append(process)
            self.model_runner = ModelRunner(config, 0, self.events)
            self.scheduler = Scheduler(
                config["max_num_sequences"],
                config["max_num_batched_tokens"],
                config["max_cached_blocks"],
                config["block_size"],
                config["eos"],
                trace_callback=trace_callback,
                enable_chunked_prefill=config["enable_chunked_prefill"],
                enable_prefix_caching=config["enable_prefix_caching"],
                prefill_scheduler=config["prefill_scheduler"],
                max_prefill_chunk_tokens=config["max_prefill_chunk_tokens"],
                prefill_aging_steps=config["prefill_aging_steps"],
                tokenizer=self.tokenizer,
            )
            if config["kv_cache_quantization"] == "kivi":
                # Only old pages can be published, so shared prefixes never need
                # floating residual staging or an in-place lossy transition.
                self.scheduler.block_manager.prefix_residual_tokens = config[
                    "kv_cache_residual_tokens"
                ]
        except Exception:
            self._stop_workers()
            if dist.is_initialized():
                dist.destroy_process_group()
            raise
        atexit.register(self.close)

    def _stop_workers(self):
        for process in self.processes:
            if process.is_alive():
                process.terminate()
            process.join(timeout=5)

    def close(self):
        if self.closed:
            return
        self.closed = True
        atexit.unregister(self.close)
        try:
            if self.model_runner is not None:
                self.model_runner.call("exit")
        finally:
            self.model_runner = None
            for process in self.processes:
                process.join(timeout=5)
                if process.is_alive():
                    warnings.warn("Worker did not exit cleanly; terminating it", RuntimeWarning)
                    process.terminate()
                    process.join(timeout=5)

    exit = close  # Compatibility with the original public method.

    def __enter__(self):
        return self

    def __exit__(self, *_):
        self.close()

    def _check_open(self):
        if self.closed:
            raise RuntimeError("Engine is closed")
        if any(not process.is_alive() for process in self.processes):
            raise RuntimeError("A tensor-parallel worker exited unexpectedly")

    def _make_sequence(self, prompt, sampling_params):
        sampling_params = replace(sampling_params)  # Revalidate mutable public params.
        if any(t >= self.config["vocab_size"] for t in sampling_params.stop_token_ids):
            raise ValueError("Stop token IDs must be within the model vocabulary")
        ids = (
            self.tokenizer.encode(prompt, add_special_tokens=False)
            if isinstance(prompt, str)
            else list(prompt)
        )
        limit = min(
            sampling_params.max_model_length or self.config["max_model_length"],
            self.config["max_model_length"],
            self.config["max_cached_blocks"] * self.config["block_size"],
        )
        if len(ids) >= limit:
            raise ValueError(
                f"Prompt has {len(ids)} tokens; it must leave generation room below {limit}"
            )
        if any(
            not isinstance(token, int) or not 0 <= token < self.config["vocab_size"]
            for token in ids
        ):
            raise ValueError("Token IDs must be integers within the model vocabulary")
        return Sequence(
            ids, self.config["block_size"], replace(sampling_params, max_model_length=limit)
        )

    def add_prompt(self, prompt: str | list[int], sampling_params: SamplingParams):
        self._check_open()
        seq = self._make_sequence(prompt, sampling_params)
        self.scheduler.add_sequence(seq)
        return seq.seq_id

    def prefix_cache_stats(self) -> dict:
        self._check_open()
        return self.scheduler.block_manager.cache_stats()

    def get_sequence(self, seq_id: int) -> Sequence | None:
        """Inspect a live request; the synchronous engine itself is not thread-safe."""
        self._check_open()
        return self.scheduler.get_sequence(seq_id)

    def cancel_request(self, seq_id: int, reason: str = "cancelled") -> bool:
        """Call between GPU steps; ContinuousBatching handles cross-thread cancellation."""
        self._check_open()
        return self.scheduler.cancel(seq_id, reason) is not None

    def clear_prefix_cache(self):
        """Drop cached identities without changing active requests' KV ownership."""
        self._check_open()
        self.scheduler.block_manager.clear_prefix_cache()

    def step(self) -> tuple[list[tuple[int, list[int]]], int, bool]:
        self._check_open()
        sequences, is_prefill = self.scheduler.schedule()
        if not sequences:
            return [], 0, is_prefill
        count = sum(seq.num_scheduled_tokens for seq in sequences)
        try:
            if self.config["kv_cache_quantization"] == "kivi":
                manager = self.scheduler.block_manager
                state = {
                    "active": [
                        (s.seq_id, s.num_cached_tokens, list(s.block_table))
                        for s in (*self.scheduler.running, *self.scheduler.waiting)
                        if s.block_table
                    ],
                    "live": [
                        b.block_id for b in manager.blocks if b.ref_count or b.cache_key is not None
                    ],
                }
                tokens = self.model_runner.call("run", sequences, is_prefill, state)
            else:
                tokens = self.model_runner.call("run", sequences, is_prefill)
            self.scheduler.postprocess(sequences, tokens)
        except Exception:
            # A failed GPU step can leave partially written KV: prohibit further
            # generation on that engine instead of silently continuing corrupted state.
            self.close()
            raise
        return (
            [(seq.seq_id, seq.completion_token_ids) for seq in sequences if seq.is_finished],
            count,
            is_prefill,
        )

    def generate(
        self, prompts: list[str | list[int]], sampling_params: SamplingParams
    ) -> GenerationOutput:
        self._check_open()
        if not self.scheduler.is_finished():
            raise RuntimeError("Pending requests exist; drain them with step() before generate()")
        # Validate the complete batch first, so one invalid prompt leaves no queued
        # requests behind and the caller can retry with corrected input.
        sequences = [self._make_sequence(prompt, sampling_params) for prompt in prompts]
        for seq in sequences:
            self.scheduler.add_sequence(seq)
        generated = {}
        while not self.scheduler.is_finished():
            outputs, _, _ = self.step()
            generated.update(outputs)
        token_ids = [generated[seq.seq_id] for seq in sequences]
        return {
            "text": [sequence_text(seq, self.tokenizer) for seq in sequences],
            "token_ids": token_ids,
            "finish_reasons": [seq.finish_reason for seq in sequences],
            "stop_reasons": [seq.stop_reason for seq in sequences],
        }
