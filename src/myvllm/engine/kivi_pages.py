"""CPU ownership planner for a bounded floating-point page staging pool.

GPU payloads are managed elsewhere. All IDs below are physical pages. Published
prefixes must already be compressed. There is no floating shadow of old pages.
"""


class KiviPagePlanner:
    def __init__(self, pages, staging_pages, block_size):
        self.mapping = [-1] * pages
        self.counts = [0] * pages
        self.free = list(reversed(range(staging_pages)))
        self.block_size = block_size

    def prepare(self, writes, live):
        for page, slot in enumerate(self.mapping):
            if slot >= 0 and page not in live:
                self.free.append(slot)
                self.mapping[page] = -1
                self.counts[page] = 0
        for page, begin, end in writes:
            if not 0 <= begin < end <= self.block_size:
                raise ValueError("Invalid page write range")
            if begin == 0:
                self.counts[page] = 0  # new owner / recomputation
            elif self.mapping[page] < 0 or self.counts[page] < begin:
                raise RuntimeError("Cannot append to compressed or uninitialized page")
            if self.mapping[page] < 0:
                if not self.free:
                    raise RuntimeError("KIVI staging budget exhausted")
                self.mapping[page] = self.free.pop()
            self.counts[page] = max(self.counts[page], end)

    def compression_candidates(self, protected):
        return [
            page
            for page, slot in enumerate(self.mapping)
            if slot >= 0 and page not in protected and self.counts[page] == self.block_size
        ]

    def commit_compression(self, pages):
        for page in pages:
            if self.mapping[page] < 0 or self.counts[page] != self.block_size:
                raise RuntimeError("Only complete staged pages can be compressed")
            self.free.append(self.mapping[page])
            self.mapping[page] = -1


def step_plan(seqs, is_prefill, block_size, residual_tokens, state=None):
    writes = []
    progress = {}
    for seq in seqs:
        begin = seq.num_cached_tokens if is_prefill else len(seq) - 1
        end = begin + (seq.num_scheduled_tokens or len(seq) - begin) if is_prefill else len(seq)
        progress[seq.seq_id] = end
        for index in range(begin // block_size, (end + block_size - 1) // block_size):
            writes.append(
                (
                    seq.block_table[index],
                    max(begin - index * block_size, 0),
                    min(end - index * block_size, block_size),
                )
            )
    # Include unscheduled active requests, which must retain their residuals.
    active = (
        state["active"]
        if state is not None
        else [(seq.seq_id, seq.num_cached_tokens, seq.block_table) for seq in seqs]
    )
    protected = set()
    live = set(state["live"]) if state is not None else set()
    for seq_id, cached, table in active:
        end = progress.get(seq_id, cached)
        live.update(table)
        first = max(0, (end - residual_tokens) // block_size)
        protected.update(table[first : (end + block_size - 1) // block_size])
    return writes, live, protected


class DirectKiviPagePlanner(KiviPagePlanner):
    """Plan post-step mappings without storing the current chunk in FP pages.

    Attention uses old mappings plus raw current K/V. Each layer compresses all
    retiring pages before reusing their FP slots for retained tails. Publication
    of the new map waits until every layer has committed successfully.
    """

    def plan(self, writes, live, protected):
        old = self.mapping.copy()
        post = self.mapping.copy()
        counts = self.counts.copy()
        for page, begin, end in writes:
            if not 0 <= begin < end <= self.block_size:
                raise ValueError("Invalid page write range")
            if begin == 0:
                counts[page] = 0
                old[page] = -1  # recycled owner; raw rows cover every valid token
            elif old[page] < 0 or counts[page] < begin:
                raise RuntimeError("Cannot append to compressed or uninitialized page")
            counts[page] = max(counts[page], end)
        written = {page for page, _, _ in writes}
        candidates = sorted(
            page
            for page in live
            if page not in protected
            and counts[page] == self.block_size
            and (old[page] >= 0 or page in written)
        )
        free = self.free.copy()
        for page, slot in enumerate(post):
            if slot >= 0 and (page not in live or page in candidates):
                free.append(slot)
                post[page] = -1
                if page not in live:
                    counts[page] = 0
        for page, _, _ in writes:
            if page in protected and post[page] < 0:
                if not free:
                    raise RuntimeError("KIVI residual budget exhausted")
                post[page] = free.pop()
        self.pending = post, counts, free
        return old, post, candidates

    def commit(self):
        self.mapping, self.counts, self.free = self.pending
        del self.pending
