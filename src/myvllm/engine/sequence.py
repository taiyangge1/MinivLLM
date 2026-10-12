import math
from copy import copy
from enum import Enum, auto
from itertools import count

from myvllm.sampling_parameters import SamplingParams


class SequenceStatus(Enum):
    WAITING = auto()
    RUNNING = auto()
    FINISHED = auto()
    CANCELLED = auto()


class Sequence:
    counter = count()

    def __init__(
        self, token_ids: list[int], block_size: int, sampling_params: SamplingParams | None = None
    ):
        if not token_ids:
            raise ValueError("A sequence must contain at least one prompt token")
        if block_size < 1:
            raise ValueError("block_size must be positive")
        sampling_params = sampling_params or SamplingParams()
        self.block_size = block_size  # number of tokens per block
        # record sequence id
        self.seq_id = next(Sequence.counter)
        # status
        self.status = SequenceStatus.WAITING
        self.finish_reason = None
        self.first_scheduled_at = None
        self.enqueued_step = 0
        self.last_prefill_step = None
        # token ids, need copy so that it is a new list, won't be affected by outside changes
        self.token_ids = copy(token_ids)
        # last token
        self.last_token = self.token_ids[-1] if self.token_ids else None
        # num_tokens, num_prompt_tokens
        self.num_tokens = len(self.token_ids)
        self.num_prompt_tokens = len(self.token_ids)
        # num_cached_tokens = 0
        self.num_cached_tokens = 0
        # Scheduler sets the number of new KV tokens computed in this step.
        self.num_scheduled_tokens = 0
        # block_table
        self.block_table = []
        # Hashes are append-only because token history never changes on preemption.
        self.prefix_keys = []
        self.num_published_blocks = 0
        self.num_prefix_cached_tokens = 0
        # sampling_params' related things
        self.temperature = sampling_params.temperature
        self.max_tokens = sampling_params.max_tokens
        self.ignore_eos = sampling_params.ignore_eos
        self.max_model_length = sampling_params.max_model_length
        self.top_k, self.top_p, self.seed = (
            sampling_params.top_k,
            sampling_params.top_p,
            sampling_params.seed,
        )
        self.stop = sampling_params.stop
        self.stop_token_ids = sampling_params.stop_token_ids
        self.include_stop_str_in_output = sampling_params.include_stop_str_in_output
        self.stop_reason = None
        self.stream_text = False
        self.output_text = None
        self.text_delta = ""
        self.text_emitted_chars = 0
        self.emitted_text = ""

    def __len__(self):
        return self.num_tokens

    def __getitem__(self, idx):
        return self.token_ids[idx]

    @property
    def is_finished(self):
        return self.status in {SequenceStatus.FINISHED, SequenceStatus.CANCELLED}

    @property
    def num_completion_tokens(self):
        return self.num_tokens - self.num_prompt_tokens

    @property
    def needs_prefill(self):
        """Includes partial prompts and recomputation of a preempted history."""
        return self.num_cached_tokens < self.num_prompt_tokens or (
            self.num_tokens - self.num_cached_tokens > 1
        )

    @property
    def prompt_token_ids(self):
        return self.token_ids[: self.num_prompt_tokens]

    @property
    def completion_token_ids(self):
        return self.token_ids[self.num_prompt_tokens :]

    @property
    def num_cached_blocks(self):
        return int(math.ceil(self.num_cached_tokens / self.block_size))

    @property
    def num_blocks(self):
        return int(math.ceil(self.num_tokens / self.block_size))

    @property
    def last_block_num_tokens(self):
        return self.num_tokens - max(self.num_blocks - 1, 0) * self.block_size

    def block(self, i):
        assert 0 <= i < self.num_blocks, f"Block index {i} out of range [0, {self.num_blocks})"
        if i == self.num_blocks - 1:
            return self.token_ids[-self.last_block_num_tokens :]
        else:
            start_idx = i * self.block_size
            end_idx = start_idx + self.block_size
            return self.token_ids[start_idx:end_idx]

    def append_token(self, token_id):
        self.token_ids.append(token_id)
        self.last_token = token_id
        self.num_tokens += 1

    # Keep the complete state when pickled. A preempted decode request must
    # replay its entire history on every TP worker; last-token-only IPC is unsafe.
