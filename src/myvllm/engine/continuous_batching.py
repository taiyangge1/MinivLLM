"""One GPU-owning worker, bounded admission, token streams and request cancellation.

All tokenizer/engine/scheduler operations run on the worker thread. Clients only
touch command records and handles protected by conditions. Cancellation and
deadlines take effect between GPU steps; an in-flight step can emit one more token.
"""

import asyncio
import atexit
import math
import threading
import time
from collections import OrderedDict, deque
from dataclasses import dataclass, replace
from enum import Enum
from uuid import uuid4

from myvllm.engine.output import sequence_text
from myvllm.engine.sequence import Sequence
from myvllm.sampling_parameters import SamplingParams

_engine_owner = threading.Lock()


class RequestQueueFull(RuntimeError):
    """The configured limit of unfinished requests has been reached."""


class RequestFailed(RuntimeError):
    """A request failed validation or the execution worker failed."""


class RequestState(str, Enum):
    QUEUED = "queued"
    ADMITTED = "admitted"
    GENERATING = "generating"
    COMPLETED = "completed"
    CANCELLED = "cancelled"
    FAILED = "failed"


@dataclass(frozen=True)
class RequestSnapshot:
    request_id: str
    state: RequestState
    submitted_at: float
    admitted_at: float | None
    first_token_at: float | None
    finished_at: float | None
    generated_tokens: int
    finish_reason: str | None
    first_scheduled_at: float | None = None


@dataclass(frozen=True)
class TokenEvent:
    request_id: str
    token_id: int | None
    num_generated_tokens: int
    finished: bool = False
    finish_reason: str | None = None
    error: str | None = None
    generated_at: float | None = None
    text_delta: str = ""


@dataclass(frozen=True)
class RequestResult:
    request_id: str
    token_ids: tuple[int, ...]
    text: str
    finish_reason: str
    submitted_at: float
    first_token_at: float | None
    finished_at: float
    admitted_at: float | None = None
    first_scheduled_at: float | None = None
    stop_reason: str | int | None = None

    @property
    def ttft_seconds(self):
        return None if self.first_token_at is None else self.first_token_at - self.submitted_at


class RequestHandle:
    def __init__(self, manager, request_id, stream, buffer_size):
        self.request_id = request_id
        self._manager = manager
        self._stream = stream
        self._buffer_size = buffer_size
        self._condition = threading.Condition()
        self._events = deque()
        self._result = None
        self._error = None
        self._unbuffered_text = ""
        self._snapshot = RequestSnapshot(
            request_id, RequestState.QUEUED, time.perf_counter(), None, None, None, 0, None
        )

    def snapshot(self) -> RequestSnapshot:
        """Immutable lifecycle snapshot; timestamps use the monotonic perf_counter clock."""
        with self._condition:
            return self._snapshot

    def _admit(self):
        with self._condition:
            self._snapshot = replace(
                self._snapshot, state=RequestState.ADMITTED, admitted_at=time.perf_counter()
            )

    def _scheduled(self, at):
        with self._condition:
            if self._snapshot.first_scheduled_at is None and at is not None:
                self._snapshot = replace(self._snapshot, first_scheduled_at=at)

    @property
    def done(self):
        with self._condition:
            return self._result is not None

    def cancel(self):
        return self._manager._cancel_handle(self)

    def _push(self, event):
        with self._condition:
            self._snapshot = replace(
                self._snapshot,
                state=RequestState.GENERATING,
                first_token_at=self._snapshot.first_token_at or event.generated_at,
                generated_tokens=event.num_generated_tokens,
            )
            if self._stream:
                if len(self._events) >= self._buffer_size:
                    self._unbuffered_text += event.text_delta
                    return False
                self._events.append(event)
                self._condition.notify_all()
            return True

    def _finish(self, result, error, text_delta=""):
        with self._condition:
            self._result, self._error = result, error
            state = (
                RequestState.FAILED
                if error
                else (
                    RequestState.COMPLETED
                    if result.finish_reason
                    in {"eos", "max_tokens", "max_model_length", "stop_token", "stop_string"}
                    else RequestState.CANCELLED
                )
            )
            self._snapshot = replace(
                self._snapshot,
                state=state,
                finished_at=result.finished_at,
                generated_tokens=len(result.token_ids),
                finish_reason=result.finish_reason,
                first_scheduled_at=result.first_scheduled_at,
            )
            if self._stream:
                # Reserve one terminal event beyond the bounded token buffer.
                self._events.append(
                    TokenEvent(
                        self.request_id,
                        None,
                        len(result.token_ids),
                        True,
                        result.finish_reason,
                        str(error) if error is not None else None,
                        text_delta=self._unbuffered_text + text_delta,
                    )
                )
            self._condition.notify_all()

    def result(self, timeout=None) -> RequestResult:
        """Wait for completion. This timeout only stops waiting, not generation."""
        with self._condition:
            if not self._condition.wait_for(lambda: self._result is not None, timeout):
                raise TimeoutError(f"Timed out waiting for request {self.request_id}")
            if self._error is not None:
                raise RequestFailed(
                    f"Request {self.request_id} failed: {self._error}"
                ) from self._error
            return self._result

    def next_event(self, timeout=None) -> TokenEvent | None:
        """Return a token/terminal event; None means the stream has been exhausted."""
        if not self._stream:
            raise ValueError("Submit with stream=True to consume token events")
        with self._condition:
            if not self._condition.wait_for(
                lambda: self._events or self._result is not None, timeout
            ):
                raise TimeoutError(f"Timed out waiting for request {self.request_id}")
            return self._events.popleft() if self._events else None

    def __iter__(self):
        try:
            while (event := self.next_event()) is not None:
                yield event
                if event.finished:
                    return
        finally:
            if not self.done:
                self.cancel()

    async def async_result(self, timeout=None):
        try:
            return await asyncio.to_thread(self.result, timeout)
        except asyncio.CancelledError:
            self.cancel()
            raise

    def __aiter__(self):
        async def events():
            try:
                while (event := await asyncio.to_thread(self.next_event)) is not None:
                    yield event
                    if event.finished:
                        return
            finally:
                if not self.done:
                    self.cancel()

        return events()


@dataclass
class _Request:
    handle: RequestHandle
    prompt: str | list[int]
    params: SamplingParams
    submitted_at: float
    deadline: float | None
    seq: Sequence | None = None
    emitted: int = 0
    first_token_at: float | None = None
    cancel_reason: str | None = None


def _create_engine(config, trace_callback):
    from myvllm.engine.llm_engine import LLMEngine

    return LLMEngine(config, trace_callback=trace_callback)


class ContinuousBatching:
    """Thread-safe request manager; owns its engine for the entire lifetime.

    max_pending_requests bounds all unfinished requests, including running ones.
    Submit stream=False for result-only clients. A stream whose token buffer fills
    is cancelled with slow_consumer, so it cannot block other GPU requests.
    """

    def __init__(
        self,
        config,
        *,
        max_pending_requests=128,
        max_buffered_tokens=64,
        trace_callback=None,
        _engine_factory=None,
    ):
        for value in (max_pending_requests, max_buffered_tokens):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError("Request and stream buffer limits must be positive integers")
        self._condition = threading.Condition()
        self._requests = {}
        self._pending = OrderedDict()
        self._active = {}
        self._limit = max_pending_requests
        self._buffer_size = max_buffered_tokens
        self._closing = False
        self._drain = True
        self._closed = False
        self._startup_error = None
        self._worker_error = None
        self._started = threading.Event()
        self._stats = dict(
            accepted=0,
            completed=0,
            cancelled=0,
            failed=0,
            rejected=0,
            engine_waiting=0,
            running=0,
            steps=0,
            generated_tokens=0,
            used_kv_blocks=0,
            free_kv_blocks=0,
        )
        self._thread = threading.Thread(
            target=self._run,
            args=(dict(config), trace_callback, _engine_factory or _create_engine),
            name="minivllm-continuous-batching",
            daemon=True,
        )
        self._thread.start()
        self._started.wait()
        if self._startup_error is not None:
            self._thread.join()
            raise RuntimeError(
                "Continuous batching engine initialization failed"
            ) from self._startup_error
        self._atexit_close = lambda: self.close(drain=False)
        atexit.register(self._atexit_close)

    def submit(
        self, prompt, sampling_params=None, *, request_id=None, stream=False, request_timeout=None
    ) -> RequestHandle:
        if request_timeout is not None and (
            isinstance(request_timeout, bool)
            or not isinstance(request_timeout, (int, float))
            or not math.isfinite(request_timeout)
            or request_timeout <= 0
        ):
            raise ValueError("request_timeout must be finite and positive")
        request_id = uuid4().hex if request_id is None else request_id
        if not isinstance(request_id, str) or not request_id:
            raise ValueError("request_id must be a nonempty string")
        if not isinstance(stream, bool):
            raise ValueError("stream must be a boolean")
        params = replace(sampling_params or SamplingParams())
        prompt = prompt if isinstance(prompt, str) else list(prompt)
        with self._condition:
            if self._closing or self._closed:
                raise RuntimeError("Continuous batching manager is closing or closed")
            if request_id in self._requests:
                raise ValueError(f"Request ID is already active: {request_id}")
            if len(self._requests) >= self._limit:
                self._stats["rejected"] += 1
                raise RequestQueueFull("Too many unfinished requests")
            handle = RequestHandle(self, request_id, stream, self._buffer_size)
            now = handle.snapshot().submitted_at
            request = _Request(
                handle,
                prompt,
                params,
                now,
                now + request_timeout if request_timeout is not None else None,
            )
            self._requests[request_id] = self._pending[request_id] = request
            self._stats["accepted"] += 1
            self._condition.notify_all()
            return handle

    def _cancel_handle(self, handle):
        with self._condition:
            request = self._requests.get(handle.request_id)
            if request is None or request.handle is not handle or request.cancel_reason is not None:
                return False
            request.cancel_reason = "cancelled"
            self._condition.notify_all()
            return True

    def cancel(self, request_id):
        with self._condition:
            request = self._requests.get(request_id)
            return False if request is None else self._cancel_handle(request.handle)

    def stats(self):
        with self._condition:
            return {
                **self._stats,
                "waiting": len(self._pending) + self._stats["engine_waiting"],
                "unfinished": len(self._requests),
                "closed": self._closed,
                "error": str(self._worker_error) if self._worker_error is not None else None,
            }

    def _complete(self, engine, request, reason, error=None):
        seq = request.seq
        tokens = tuple(seq.completion_token_ids) if seq is not None else ()
        # Decoding failure must not prevent terminal notification to any client.
        try:
            text = sequence_text(seq, engine.tokenizer) if engine and seq is not None else ""
        except Exception as exc:
            text, reason, error = "", "error", exc
        result = RequestResult(
            request.handle.request_id,
            tokens,
            text,
            reason,
            request.submitted_at,
            request.first_token_at,
            time.perf_counter(),
            request.handle.snapshot().admitted_at,
            seq.first_scheduled_at if seq is not None else None,
            seq.stop_reason if seq is not None else None,
        )
        with self._condition:
            key = request.handle.request_id
            if self._requests.get(key) is not request:
                return
            self._requests.pop(key)
            self._pending.pop(key, None)
            if seq is not None:
                self._active.pop(seq.seq_id, None)
            metric = (
                "failed"
                if error is not None
                else (
                    "completed"
                    if reason
                    in {"eos", "max_tokens", "max_model_length", "stop_token", "stop_string"}
                    else "cancelled"
                )
            )
            self._stats[metric] += 1
            request.handle._finish(result, error, seq.text_delta if seq is not None else "")
            if seq is not None:
                seq.text_delta = ""
            self._condition.notify_all()

    def _cancel_at_boundary(self, engine):
        now = time.perf_counter()
        with self._condition:
            requests = list(self._requests.values())
            for request in requests:
                if request.cancel_reason is None:
                    if self._closing and not self._drain:
                        request.cancel_reason = "shutdown"
                    elif request.deadline is not None and now >= request.deadline:
                        request.cancel_reason = "timeout"
        for request in requests:
            if request.cancel_reason is not None:
                if request.seq is not None:
                    engine.cancel_request(request.seq.seq_id, request.cancel_reason)
                self._complete(engine, request, request.cancel_reason)

    def _refresh_stats(self, engine):
        with self._condition:
            manager = engine.scheduler.block_manager
            self._stats.update(
                engine_waiting=len(engine.scheduler.waiting),
                running=len(engine.scheduler.running),
                used_kv_blocks=len(manager.used_block_ids),
                free_kv_blocks=len(manager.free_block_ids),
            )

    def _run(self, config, trace_callback, factory):
        engine = None
        owns_engine = False
        try:
            if factory is _create_engine:
                # The existing execution context is process-global. Prevent two
                # GPU manager threads from replacing each other's attention metadata.
                owns_engine = _engine_owner.acquire(blocking=False)
                if not owns_engine:
                    raise RuntimeError(
                        "Only one ContinuousBatching GPU manager per process is supported"
                    )
            engine = factory(config, trace_callback=trace_callback)
            # Manager shutdown must precede engine shutdown, on the owning thread.
            atexit.unregister(engine.close)
            self._refresh_stats(engine)
            self._started.set()
            while True:
                self._cancel_at_boundary(engine)
                with self._condition:
                    admissions = [
                        self._pending.popitem(last=False)[1]
                        for _ in range(min(len(self._pending), engine.config["max_num_sequences"]))
                    ]
                for request in admissions:
                    try:
                        sid = engine.add_prompt(request.prompt, request.params)
                        request.seq = engine.get_sequence(sid)
                        if request.seq is None:
                            raise RuntimeError("Submitted request was not queued")
                        request.seq.stream_text = request.handle._stream
                        with self._condition:
                            self._active[sid] = request
                        request.handle._admit()
                    except (ValueError, TypeError) as exc:
                        self._complete(engine, request, "error", exc)
                self._cancel_at_boundary(engine)
                self._refresh_stats(engine)
                if engine.scheduler.is_finished():
                    with self._condition:
                        if self._closing and not self._requests:
                            break
                        if not self._pending:
                            self._stats.update(engine_waiting=0, running=0)
                            self._condition.wait()
                    continue
                engine.step()
                now = time.perf_counter()
                with self._condition:
                    active = list(self._active.values())
                    self._stats["steps"] += 1
                for request in active:
                    seq = request.seq
                    request.handle._scheduled(seq.first_scheduled_at)
                    if seq.num_completion_tokens > request.emitted:
                        if seq.num_completion_tokens != request.emitted + 1:
                            raise RuntimeError("Expected at most one generated token per GPU step")
                        request.emitted += 1
                        if request.first_token_at is None:
                            request.first_token_at = now
                        with self._condition:
                            self._stats["generated_tokens"] += 1
                        event = TokenEvent(
                            request.handle.request_id,
                            seq.last_token,
                            request.emitted,
                            generated_at=now,
                            text_delta=seq.text_delta,
                        )
                        if not request.handle._push(event):
                            with self._condition:
                                if request.cancel_reason is None:
                                    request.cancel_reason = "slow_consumer"
                        seq.text_delta = ""
                    if seq.is_finished:
                        self._complete(engine, request, request.cancel_reason or seq.finish_reason)
                self._cancel_at_boundary(engine)
                self._refresh_stats(engine)
        except Exception as exc:
            self._worker_error = exc
            if not self._started.is_set():
                self._startup_error = exc
            with self._condition:
                self._closing = True
                requests = list(self._requests.values())
            for request in requests:
                self._complete(engine, request, "error", exc)
        finally:
            try:
                if engine is not None:
                    engine.close()
            except Exception as exc:
                self._worker_error = exc
            finally:
                if owns_engine:
                    _engine_owner.release()
                with self._condition:
                    self._closed = True
                    self._stats.update(engine_waiting=0, running=0, used_kv_blocks=0)
                    self._condition.notify_all()
                self._started.set()

    def close(self, *, drain=True, timeout=None):
        if threading.current_thread() is self._thread:
            raise RuntimeError("Cannot close the manager from its execution callback")
        with self._condition:
            self._closing = True
            self._drain = self._drain and drain
            self._condition.notify_all()
        self._thread.join(timeout)
        if self._thread.is_alive():
            raise TimeoutError("Execution worker is still finishing an in-flight GPU step")
        atexit.unregister(self._atexit_close)

    def __enter__(self):
        return self

    def __exit__(self, exc_type, *_):
        self.close(drain=exc_type is None)
