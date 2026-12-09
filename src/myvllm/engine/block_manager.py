"""Paged KV ownership and optional immutable full-block prefix sharing.

Zero-reference blocks remain reusable in LRU release order, retaining cached KV
until reassigned. Partial tail blocks are private, so no copy-on-write is needed.
Cache identities are local to one engine/model and contain a chained SHA-256
hash of token IDs, including every preceding block.
"""

import hashlib
import struct
from collections import OrderedDict
from dataclasses import dataclass

from myvllm.engine.sequence import Sequence


@dataclass
class Block:
    block_id: int
    ref_count: int = 0
    cache_key: bytes | None = None


class BlockManager:
    def __init__(self, num_blocks: int, block_size: int, enable_prefix_caching=False):
        if num_blocks < 1 or block_size < 1:
            raise ValueError("num_blocks and block_size must be positive")
        self.prefix_residual_tokens = 0
        self.block_size = block_size
        self.enable_prefix_caching = enable_prefix_caching
        self.blocks = [Block(i) for i in range(num_blocks)]
        # Ordered set gives O(1) removal when a free cached block becomes shared.
        self.free_block_ids = OrderedDict.fromkeys(range(num_blocks))
        self.used_block_ids: set[int] = set()
        self.cached_blocks: dict[bytes, int] = {}
        self.lookups = self.hits = self.hit_tokens = self.evictions = 0

    def _forget(self, block):
        if block.cache_key is not None:
            if self.cached_blocks.get(block.cache_key) == block.block_id:
                del self.cached_blocks[block.cache_key]
            block.cache_key = None

    def _allocate_block(self) -> int:
        block_id, _ = self.free_block_ids.popitem(last=False)
        block = self.blocks[block_id]
        if block.cache_key is not None:
            self.evictions += 1
            self._forget(block)
        block.ref_count = 1
        self.used_block_ids.add(block_id)
        return block_id

    def _keys(self, seq, count):
        while len(seq.prefix_keys) < count:
            index = len(seq.prefix_keys)
            parent = seq.prefix_keys[-1] if index else bytes(32)
            tokens = seq.token_ids[index * self.block_size : (index + 1) * self.block_size]
            # Fixed-width IDs avoid ambiguous concatenation. Block size/model
            # identity are fixed within this manager's lifetime.
            seq.prefix_keys.append(
                hashlib.sha256(parent + struct.pack(f"<{len(tokens)}q", *tokens)).digest()
            )
        return seq.prefix_keys[:count]

    def get_prefix(self, seq: Sequence) -> list[int]:
        """Longest available full prefix, leaving >=1 token to produce logits."""
        if not self.enable_prefix_caching:
            return []
        result = []
        for key in self._keys(seq, (len(seq) - 1) // self.block_size):
            block_id = self.cached_blocks.get(key)
            if block_id is None:
                break
            result.append(block_id)
        return result

    def prefix_capacity(self, seq: Sequence) -> tuple[int, int]:
        """Read-only admission plan: cached tokens and capacity for new suffix."""
        prefix = self.get_prefix(seq)
        free_hits = sum(self.blocks[i].ref_count == 0 for i in prefix)
        return len(prefix) * self.block_size, (
            len(self.free_block_ids) - free_hits
        ) * self.block_size

    def acquire_prefix(self, seq: Sequence) -> int:
        if seq.block_table or seq.block_size != self.block_size:
            raise ValueError("Prefix acquisition requires an empty matching block table")
        prefix = self.get_prefix(seq)
        for block_id in prefix:
            block = self.blocks[block_id]
            if not block.ref_count:
                del self.free_block_ids[block_id]
                self.used_block_ids.add(block_id)
            block.ref_count += 1
        seq.block_table = prefix
        seq.num_cached_tokens = len(prefix) * self.block_size
        seq.num_prefix_cached_tokens = seq.num_cached_tokens
        seq.num_published_blocks = len(prefix)
        if self.enable_prefix_caching:
            self.lookups += 1
            self.hits += bool(prefix)
            self.hit_tokens += seq.num_cached_tokens
        return seq.num_cached_tokens

    def publish(self, seq: Sequence) -> None:
        """Publish only KV committed after a successful model step."""
        if not self.enable_prefix_caching:
            return
        count = max(0, seq.num_cached_tokens - self.prefix_residual_tokens) // self.block_size
        keys = self._keys(seq, count)
        for index in range(seq.num_published_blocks, count):
            key = keys[index]
            block = self.blocks[seq.block_table[index]]
            if key not in self.cached_blocks:
                if block.cache_key is not None and block.cache_key != key:
                    raise RuntimeError("Attempted mutation of a cached full KV block")
                block.cache_key = key
                self.cached_blocks[key] = block.block_id
            # A simultaneous miss can compute duplicate KV. Keep its private
            # block; do not redirect a block table whose slots were just written.
        seq.num_published_blocks = count

    def can_allocate(self, seq):
        cached, capacity = self.prefix_capacity(seq)
        return len(seq) - cached <= capacity

    def allocate(self, seq):
        if seq.block_size != self.block_size or seq.block_table:
            raise ValueError("Sequence block size must match and block table must be empty")
        if not self.can_allocate(seq):
            raise RuntimeError("Insufficient free KV blocks")
        self.acquire_prefix(seq)
        self.reserve(seq, len(seq))

    def deallocate(self, seq):
        for block_id in seq.block_table:
            block = self.blocks[block_id]
            if block.ref_count <= 0:
                raise RuntimeError("KV block double release")
            block.ref_count -= 1
            if not block.ref_count:
                self.used_block_ids.remove(block_id)
                self.free_block_ids[block_id] = None
                if self.enable_prefix_caching and block.cache_key is None:
                    # Reuse empty/private tails before evicting useful prefixes.
                    self.free_block_ids.move_to_end(block_id, last=False)
        seq.block_table.clear()
        seq.num_cached_tokens = 0
        seq.num_published_blocks = 0

    def can_append(self, seq):
        return self.can_reserve(seq, len(seq))

    def can_reserve(self, seq, num_tokens):
        needed = (num_tokens + self.block_size - 1) // self.block_size
        return max(0, needed - len(seq.block_table)) <= len(self.free_block_ids)

    def reserve(self, seq, num_tokens):
        if seq.block_size != self.block_size or not 0 < num_tokens <= len(seq):
            raise ValueError("Invalid KV reservation")
        if not self.can_reserve(seq, num_tokens):
            raise RuntimeError("Insufficient free KV blocks")
        needed = (num_tokens + self.block_size - 1) // self.block_size
        while len(seq.block_table) < needed:
            seq.block_table.append(self._allocate_block())

    def append(self, seq):
        self.reserve(seq, len(seq))

    def cache_stats(self):
        return dict(
            enabled=self.enable_prefix_caching,
            lookups=self.lookups,
            hits=self.hits,
            hit_tokens=self.hit_tokens,
            evictions=self.evictions,
            cached_blocks=len(self.cached_blocks),
            reclaimable_cached_blocks=sum(
                self.blocks[i].ref_count == 0 for i in self.cached_blocks.values()
            ),
        )

    def clear_prefix_cache(self):
        for block in self.blocks:
            self._forget(block)
        # Previously active full blocks must stay uncached until released; they
        # remain immutable and safe for existing readers.
