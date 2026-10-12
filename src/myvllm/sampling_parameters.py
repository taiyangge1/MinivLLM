import math
from dataclasses import dataclass


@dataclass
class SamplingParams:
    temperature: float = 1.0
    max_tokens: int = 64
    ignore_eos: bool = False
    max_model_length: int | None = None
    top_k: int = -1
    top_p: float = 1.0
    seed: int | None = None
    stop: str | tuple[str, ...] | list[str] | None = None
    stop_token_ids: tuple[int, ...] | list[int] | None = None
    include_stop_str_in_output: bool = False

    def __post_init__(self):
        if (
            isinstance(self.temperature, bool)
            or not isinstance(self.temperature, (int, float))
            or not math.isfinite(self.temperature)
            or self.temperature < 0
        ):
            raise ValueError("temperature must be finite and nonnegative; 0 selects greedy")
        if (
            isinstance(self.top_k, bool)
            or not isinstance(self.top_k, int)
            or (self.top_k != -1 and self.top_k < 1)
        ):
            raise ValueError("top_k must be -1 (disabled) or a positive integer")
        if (
            isinstance(self.top_p, bool)
            or not isinstance(self.top_p, (int, float))
            or not math.isfinite(self.top_p)
            or not 0 < self.top_p <= 1
        ):
            raise ValueError("top_p must be in (0, 1]")
        if self.seed is not None and (
            isinstance(self.seed, bool)
            or not isinstance(self.seed, int)
            or not 0 <= self.seed < 2**63
        ):
            raise ValueError("seed must be an integer in [0, 2**63) or None")
        for key in ("ignore_eos", "include_stop_str_in_output"):
            if not isinstance(getattr(self, key), bool):
                raise ValueError(f"{key} must be a boolean")
        if isinstance(self.stop, str):
            self.stop = (self.stop,)
        elif self.stop is None:
            self.stop = ()
        elif isinstance(self.stop, (list, tuple)):
            self.stop = tuple(self.stop)
        else:
            raise ValueError("stop must be a string or a sequence of strings")
        if any(not isinstance(s, str) or not s for s in self.stop):
            raise ValueError("Stop strings must be nonempty strings")
        if self.stop_token_ids is None:
            self.stop_token_ids = ()
        elif isinstance(self.stop_token_ids, (list, tuple)):
            self.stop_token_ids = tuple(self.stop_token_ids)
        else:
            raise ValueError("stop_token_ids must be a sequence of token IDs")
        if any(isinstance(t, bool) or not isinstance(t, int) or t < 0 for t in self.stop_token_ids):
            raise ValueError("Stop token IDs must be nonnegative integers")
        for key in ("max_tokens", "max_model_length"):
            value = getattr(self, key)
            if key == "max_model_length" and value is None:
                continue
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError(f"{key} must be a positive integer")
