"""Lightweight public API; CPU-only scheduler tests do not import CUDA modules."""

from .sampling_parameters import SamplingParams

__all__ = [
    "LLM",
    "LLMEngine",
    "SamplingParams",
    "ContinuousBatching",
    "RequestHandle",
    "RequestResult",
    "TokenEvent",
    "RequestQueueFull",
    "RequestFailed",
    "RequestState",
    "RequestSnapshot",
]


def __getattr__(name):
    if name in {
        "ContinuousBatching",
        "RequestHandle",
        "RequestResult",
        "TokenEvent",
        "RequestQueueFull",
        "RequestFailed",
        "RequestState",
        "RequestSnapshot",
    }:
        from .engine import continuous_batching

        return getattr(continuous_batching, name)
    if name in {"LLM", "LLMEngine"}:
        from .engine.llm_engine import LLMEngine

        return LLMEngine
    raise AttributeError(name)
