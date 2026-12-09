"""Engine-local, content-addressed and byte-bounded visual feature LRU.

Cache tensors are owned copies and are read-only to callers. Eviction removes
cache ownership; active requests may still pin features until finish/cancel.
Text KV and prompt-specific positions are never shared by this cache.
"""

import hashlib
from collections import OrderedDict


def feature_key(inputs, namespace):
    digest = hashlib.sha256(namespace.encode())
    for name in ("pixel_values", "image_grid_thw"):
        tensor = inputs[name].detach().cpu().contiguous()
        digest.update(f"{name}:{tensor.dtype}:{tuple(tensor.shape)}".encode())
        digest.update(tensor.numpy().tobytes())
    return digest.hexdigest()


class VisionFeatureCache:
    def __init__(self, capacity_bytes, max_entries):
        self.capacity_bytes, self.max_entries = capacity_bytes, max_entries
        self.entries = OrderedDict()
        self.bytes = self.hits = self.misses = self.evictions = self.oversized = 0

    def get(self, key):
        if not self.capacity_bytes:
            return None
        item = self.entries.get(key)
        if item is None:
            self.misses += 1
            return None
        self.entries.move_to_end(key)
        self.hits += 1
        return item[0]

    def put(self, key, tensors):
        size = sum(t.numel() * t.element_size() for t in tensors)
        if not self.capacity_bytes:
            return tensors
        if size > self.capacity_bytes:
            self.oversized += 1
            return tensors
        if key in self.entries:
            self.bytes -= self.entries.pop(key)[1]
        while self.entries and (
            self.bytes + size > self.capacity_bytes or len(self.entries) >= self.max_entries
        ):
            _, (_, evicted) = self.entries.popitem(last=False)
            self.bytes -= evicted
            self.evictions += 1
        # A view can otherwise keep a larger vision intermediate alive than its
        # numel suggests. Own exactly the bytes accounted by the cache budget.
        owned = tuple(t.detach().clone().contiguous() for t in tensors)
        self.entries[key] = (owned, size)
        self.bytes += size
        return owned

    def clear(self):
        self.entries.clear()
        self.bytes = 0

    def stats(self):
        return dict(
            capacity_bytes=self.capacity_bytes,
            bytes=self.bytes,
            entries=len(self.entries),
            hits=self.hits,
            misses=self.misses,
            evictions=self.evictions,
            oversized=self.oversized,
        )
