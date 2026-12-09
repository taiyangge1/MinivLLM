"""Isolated single-image Qwen3-VL API; text-only APIs remain independent."""

from .inputs import MultimodalRequest

__all__ = ["MultimodalLLM", "MultimodalRequest"]


def __getattr__(name):
    if name == "MultimodalLLM":
        from .engine import MultimodalLLM

        return MultimodalLLM
    raise AttributeError(name)
