"""Legacy full-prefill scheduling, optional decode-first chunked scheduling.

Chunked batches share one token budget. Intermediate chunks only commit KV;
recompute preemption releases whole requests and retains their token history.
"""

from collections import deque
from collections.abc import Callable
from time import perf_counter

from myvllm.engine.block_manager import BlockManager
from myvllm.engine.output import update_text
from myvllm.engine.sequence import Sequence, SequenceStatus


class Scheduler:
    def __init__(
        self,
        max_num_sequences: int,
        max_num_batched_tokens: int,
        max_cached_blocks: int,
        block_size: int,
        eos: int | list[int] | None,
        trace_callback: Callable[[dict], None] | None = None,
        enable_chunked_prefill: bool = False,
        enable_prefix_caching: bool = False,
        prefill_scheduler: str = "fifo",
        max_prefill_chunk_tokens: int | None = None,
        prefill_aging_steps: int = 8,
        tokenizer=None,
    ):
        if max_num_sequences < 1 or max_num_batched_tokens < 1:
            raise ValueError("Scheduling budgets must be positive")
        if prefill_scheduler not in {"fifo", "fair"}:
            raise ValueError("prefill_scheduler must be fifo or fair")
        for value in (max_prefill_chunk_tokens, prefill_aging_steps):
            if value is not None and (
                isinstance(value, bool) or not isinstance(value, int) or value < 1
            ):
                raise ValueError("Prefill chunk limit and aging interval must be positive integers")
        if prefill_aging_steps is None:
            raise ValueError("prefill_aging_steps must be positive")
        if not enable_chunked_prefill and (
            prefill_scheduler != "fifo" or max_prefill_chunk_tokens is not None
        ):
            raise ValueError("Prefill fairness and chunk limits require chunked prefill")
        self.prefill_scheduler = prefill_scheduler
        self.max_prefill_chunk_tokens = max_prefill_chunk_tokens or max_num_batched_tokens
        self.prefill_aging_steps = prefill_aging_steps
        self.tokenizer = tokenizer
        # KV 块的分配/回收全部委托给 BlockManager；Scheduler 自己不碰显存。
        self.block_manager = BlockManager(max_cached_blocks, block_size, enable_prefix_caching)
        # 单步 token 预算；启用分块后，一条 prompt 可以跨多个调度步。
        self.max_num_batched_tokens = max_num_batched_tokens
        self.enable_chunked_prefill = enable_chunked_prefill
        # 活跃请求数上限；waiting 队列不受此上限约束。
        self.max_num_sequences = max_num_sequences
        # 两个队列都是 FIFO：队头是"来得更早"的请求。
        self.waiting: deque[Sequence] = deque()
        self.running: deque[Sequence] = deque()
        # eos 可能是 int / list / None，统一归一化成 set，方便后面用 in 判断。
        # 末尾减去 {None} 是为了让未配置 eos 的情况不留下一个 None 元素。
        self.eos = set(eos if isinstance(eos, (list, tuple, set)) else [eos]) - {None}
        self.trace_callback = trace_callback
        self.step_id = 0

    def _record_scheduled(self, seqs, **details):
        """Commit scheduling metadata independently of optional trace output."""
        now = perf_counter()
        for seq in seqs:
            if seq.first_scheduled_at is None:
                seq.first_scheduled_at = now
            if seq.needs_prefill:
                seq.last_prefill_step = self.step_id
        self.trace("scheduled", seqs, **details)

    def trace(self, event: str, seqs=(), **details):
        """Emit detached CPU snapshots; disabled tracing does not build snapshots.

        The callback runs synchronously and should not mutate scheduler state.
        Token IDs may contain user input; tracing is explicitly opt-in.
        """
        if self.trace_callback is None:
            return
        manager = self.block_manager
        self.trace_callback(
            {
                "event": event,
                "step": self.step_id,
                "time": perf_counter(),
                "waiting": [seq.seq_id for seq in self.waiting],
                "running": [seq.seq_id for seq in self.running],
                "free_blocks": len(manager.free_block_ids),
                "used_blocks": len(manager.used_block_ids),
                "prefix_cache": manager.cache_stats(),
                "sequences": [
                    {
                        "seq_id": seq.seq_id,
                        "status": seq.status.name,
                        "finish_reason": seq.finish_reason,
                        "stop_reason": seq.stop_reason,
                        "first_scheduled_at": seq.first_scheduled_at,
                        "last_prefill_step": seq.last_prefill_step,
                        "num_tokens": len(seq),
                        "num_prompt_tokens": seq.num_prompt_tokens,
                        "num_completion_tokens": seq.num_completion_tokens,
                        "num_cached_tokens": seq.num_cached_tokens,
                        "num_prefix_cached_tokens": seq.num_prefix_cached_tokens,
                        "num_scheduled_tokens": seq.num_scheduled_tokens,
                        "needs_prefill": seq.needs_prefill,
                        "num_blocks": seq.num_blocks,
                        "block_table": list(seq.block_table),
                        "last_token": seq.last_token,
                        "token_ids": list(seq.token_ids),
                    }
                    for seq in seqs
                ],
                **details,
            }
        )

    def is_finished(self):
        # 两个队列都空 = 所有请求都已结束（结束的请求会被移出 running）。
        return not self.waiting and not self.running

    def get_sequence(self, seq_id: int) -> Sequence | None:
        return next((seq for seq in (*self.waiting, *self.running) if seq.seq_id == seq_id), None)

    def cancel(self, seq_id: int, reason: str = "cancelled") -> Sequence | None:
        """Cancel at a step boundary; release only this request's KV references."""
        for queue in (self.waiting, self.running):
            seq = next((seq for seq in queue if seq.seq_id == seq_id), None)
            if seq is not None:
                queue.remove(seq)
                self.block_manager.deallocate(seq)
                if self.tokenizer is not None and (seq.stop or seq.stream_text):
                    update_text(seq, self.tokenizer, reason)
                seq.num_scheduled_tokens = 0
                seq.status = SequenceStatus.CANCELLED
                seq.finish_reason = reason
                self.trace("cancel", [seq], reason=reason)
                return seq
        return None

    def add_sequence(self, sequence: Sequence):
        # 入口处的三道校验：尽早挡住不可能的请求，避免它们入队后才在
        # schedule() 里失败 —— 那时已经很难判断该丢弃谁了。
        if sequence.stop and self.tokenizer is None:
            raise ValueError("Stop strings require a tokenizer")
        if sequence.block_size != self.block_manager.block_size:
            raise ValueError("Sequence and scheduler block_size must match")
        if sequence.num_blocks > len(self.block_manager.blocks):
            raise ValueError("Prompt exceeds KV cache capacity")
        # 这条最要紧：单条 prompt 的 token 数不能超过单步预算。
        # 因为不支持 chunked prefill，超了不是"本轮装不下"而是"永远装不下"，
        # 所以直接拒绝，而不是留给调度器慢慢试。
        if not self.enable_chunked_prefill and len(sequence) > self.max_num_batched_tokens:
            raise ValueError(
                "Prompt exceeds max_num_batched_tokens; chunked prefill is not supported"
            )
        sequence.enqueued_step = self.step_id
        self.waiting.append(sequence)
        self.trace("enqueue", [sequence])

    def schedule(self) -> tuple[list[Sequence], bool]:
        if self.enable_chunked_prefill:
            return self._schedule_chunked()
        # 返回值：(本步要跑的序列, 这一步是不是 prefill 步)。
        # is_prefill 决定 model_runner 走哪条打包路径、attention 用哪个 kernel。
        scheduled = []
        tokens = 0
        self.step_id += 1
        self.trace("before_schedule", list(self.waiting) + list(self.running))

        # ---------- 第一段：prefill ----------
        # 把等待队列里的新请求尽量塞进本步。
        # 把 running 也算进并发上限：否则反复做 prefill 会把活跃请求数越堆越多，
        # 悄悄突破 max_num_sequences 的承诺。
        while self.waiting and len(self.running) < self.max_num_sequences:
            seq = self.waiting[0]  # 只窥视不弹出：下面可能 break 而什么都不做
            # 单条就超预算 —— 没有 chunked prefill，它永远装不下，属于配置错误
            # （比如被抢占后历史变长了），因此抛错而不是 break。
            if len(seq) > self.max_num_batched_tokens:
                raise RuntimeError(
                    "Recompute exceeds prefill budget; increase max_num_batched_tokens"
                )
            # 队首装不下就 break，不再尝试后面的请求：waiting 保持严格 FIFO 公平性，
            # 代价是队头阻塞 —— 一个长请求会挡住它后面所有短请求。
            # 两种情况会 break：加上它以后 token 总数超预算；或空闲 KV 块不够。
            cached, _ = self.block_manager.prefix_capacity(seq)
            count = len(seq) - cached
            if tokens + count > self.max_num_batched_tokens or not self.block_manager.can_allocate(
                seq
            ):
                break
            # 决策落地：出队 → 分配 KV 块 → 转 RUNNING → 进入本步批次。
            self.waiting.popleft()
            self.block_manager.allocate(seq)
            self._trace_prefix(seq)
            seq.status = SequenceStatus.RUNNING
            self.running.append(seq)
            seq.num_scheduled_tokens = count
            scheduled.append(seq)
            tokens += count
        # 只要 prefill 排出了东西就立刻返回，本轮不做 decode。
        # 这就是 prefill-first：decode 只在没东西可 prefill 时才轮到。
        if scheduled:
            self._record_scheduled(scheduled, phase="prefill")
            return scheduled, True

        # ---------- 第二段：decode ----------
        # 走到这里说明本轮没有任何 prefill 可做，所以 scheduled 此刻一定是空的。
        preempted = False
        # decode 每个序列只产出 1 个 token，于是"序列数"和"token 数"是同一个量，
        # 这里直接用 len(scheduled) 同时充当两个上限的比较对象。
        while self.running and len(scheduled) < min(
            self.max_num_sequences, self.max_num_batched_tokens
        ):
            seq = self.running.popleft()  # 取最老的请求，让它优先拿到资源
            # 序列跨过块边界就需要新块。没有空闲块时，牺牲别的请求来腾地方：
            # 被抢占的是 running 的队尾（pop，即"最新"的那个），老请求优先存活。
            while not self.block_manager.can_append(seq):
                preempted = True
                if self.running:
                    self.preempt(self.running.pop())
                else:
                    # 已经没别人可牺牲了：把 seq 自己放回 waiting。
                    # 注意 break 会跳过下面的 else 子句，所以它不会被调度。
                    self.preempt(seq)
                    break
            else:
                # while-else：只有当上面的循环"自然结束"（can_append 变成 True）
                # 才执行，也就是说确实腾出了空间，seq 才能进入本步批次。
                self.block_manager.append(seq)
                seq.num_scheduled_tokens = 1
                scheduled.append(seq)
        # 上面把元素从队头摘了出去，这里按原顺序放回队头，维持 FIFO 次序。
        # reversed + extendleft：extendleft([c, b, a]) 依次前插得到 [a, b, c, ...]。
        self.running.extendleft(reversed(scheduled))
        # 兜底：本步既没调度也没抢占，却还有活要干 —— 说明资源或预算配错了，
        # 再循环下去只会空转，不如立刻失败。
        if not scheduled and not preempted and (self.waiting or self.running):
            raise RuntimeError(
                "Scheduler made no progress; check KV capacity and scheduling budgets"
            )
        self._record_scheduled(scheduled, phase="decode")
        return scheduled, False

    def _schedule_chunked(self) -> tuple[list[Sequence], bool]:
        self.step_id += 1
        self.trace("before_schedule", list(self.waiting) + list(self.running))
        scheduled = []
        budget = self.max_num_batched_tokens
        manager = self.block_manager
        # Decode first, then unfinished prompts/recomputations. Keep queue order
        # unchanged so preemption selects newer, unscheduled requests.
        pending = sorted(self.running, key=lambda seq: seq.needs_prefill)
        # Under KV overcommit, preserve the proven oldest-running-first policy.
        # Rotating partially computed histories while evicting one another can
        # otherwise repeatedly discard work without ever completing a prompt.
        pressure = sum(seq.num_blocks for seq in self.running) > len(manager.blocks)
        fair = self.prefill_scheduler == "fair" and not pressure
        if fair:
            decodes = [seq for seq in pending if not seq.needs_prefill]
            prefills = [seq for seq in pending if seq.needs_prefill] + list(self.waiting)

            def priority(seq):
                last = (
                    seq.last_prefill_step
                    if seq.last_prefill_step is not None
                    else seq.enqueued_step
                )
                age = self.step_id - last
                if age >= self.prefill_aging_steps:
                    return (0, last, seq.seq_id)
                # Short remaining work gets an earlier chance; age continuously
                # improves priority. The aging threshold eventually overrides
                # new short arrivals. Equal sizes rotate by last service step.
                return (
                    1,
                    seq.last_prefill_step == self.step_id - 1,
                    (len(seq) - seq.num_cached_tokens) / (1 + age / self.prefill_aging_steps),
                    last,
                    seq.seq_id,
                )

            pending = decodes + sorted(prefills, key=priority)
        for seq in pending:
            if not budget:
                break
            if seq not in self.running:
                if (
                    not fair
                    or seq not in self.waiting
                    or len(self.running) >= self.max_num_sequences
                ):
                    continue
                cached, available = manager.prefix_capacity(seq)
                count = min(len(seq) - cached, budget, available, self.max_prefill_chunk_tokens)
                if not count:
                    continue
                self.waiting.remove(seq)
                manager.acquire_prefix(seq)
                self._trace_prefix(seq)
                manager.reserve(seq, cached + count)
                seq.status = SequenceStatus.RUNNING
                seq.num_scheduled_tokens = count
                self.running.append(seq)
                scheduled.append(seq)
                budget -= count
                continue
            count = min(len(seq) - seq.num_cached_tokens, budget)
            if seq.needs_prefill:
                count = min(count, self.max_prefill_chunk_tokens)
            end = seq.num_cached_tokens + count
            while not manager.can_reserve(seq, end):
                victim = next(
                    (
                        other
                        for other in reversed(self.running)
                        if other is not seq and other not in scheduled
                    ),
                    None,
                )
                if victim is None:
                    break
                self.running.remove(victim)
                self.preempt(victim)
            if not manager.can_reserve(seq, end):
                # Already scheduled requests cannot be preempted: their slots
                # belong to this GPU step. Use any remaining slots to advance.
                capacity = (len(seq.block_table) + len(manager.free_block_ids)) * manager.block_size
                count = min(count, capacity - seq.num_cached_tokens)
                if count <= 0:
                    self.running.remove(seq)
                    self.preempt(seq)
                    continue
                end = seq.num_cached_tokens + count
            manager.reserve(seq, end)
            seq.num_scheduled_tokens = count
            scheduled.append(seq)
            budget -= count

        while not fair and self.waiting and budget and len(self.running) < self.max_num_sequences:
            seq = self.waiting[0]
            cached, available = manager.prefix_capacity(seq)
            count = min(len(seq) - cached, budget, available, self.max_prefill_chunk_tokens)
            if not count:
                break
            self.waiting.popleft()
            manager.acquire_prefix(seq)
            self._trace_prefix(seq)
            manager.reserve(seq, cached + count)
            seq.status = SequenceStatus.RUNNING
            seq.num_scheduled_tokens = count
            self.running.append(seq)
            scheduled.append(seq)
            budget -= count

        if not scheduled and (self.waiting or self.running):
            raise RuntimeError("Chunked scheduler made no progress; check KV capacity")
        is_prefill = any(seq.needs_prefill for seq in scheduled)
        phase = (
            "mixed"
            if is_prefill and any(not seq.needs_prefill for seq in scheduled)
            else ("prefill" if is_prefill else "decode")
        )
        self._record_scheduled(
            scheduled,
            phase=phase,
            scheduled_tokens=sum(seq.num_scheduled_tokens for seq in scheduled),
            prefill_scheduler=self.prefill_scheduler,
            kv_pressure_fallback=pressure and self.prefill_scheduler == "fair",
        )
        return scheduled, is_prefill

    def _trace_prefix(self, seq):
        if self.block_manager.enable_prefix_caching:
            self.trace("prefix_cache", [seq], hit_tokens=seq.num_prefix_cached_tokens)

    def preempt(self, seq: Sequence) -> None:
        """抢占：释放 KV，但完整保留 token_ids —— 下次 prefill 重算整段历史。

        这是 recompute 式抢占（相对于 vLLM 的 swap 式：把 KV 换到 CPU 再换回来）。
        代价是重复计算，好处是不需要额外的换入换出带宽和显存。
        """
        previous_block_table = list(seq.block_table) if self.trace_callback else None
        self.block_manager.deallocate(seq)
        seq.status = SequenceStatus.WAITING
        seq.num_scheduled_tokens = 0
        # 插回队首：它已经做过一些工作，下一轮优先重算它，避免被反复饿死。
        self.waiting.appendleft(seq)
        self.trace("preempt", [seq], released_blocks=previous_block_table)

    def postprocess(self, seqs: list[Sequence], token_ids: list[int | None]) -> None:
        """Commit KV progress; intermediate chunks must not append sampled tokens."""
        if len(seqs) != len(token_ids):
            raise ValueError("Expected one result per scheduled sequence")
        for seq, token_id in zip(seqs, token_ids):
            end = seq.num_cached_tokens + seq.num_scheduled_tokens
            if not seq.num_scheduled_tokens or end > len(seq):
                raise ValueError("Invalid scheduled KV progress")
            if (end == len(seq)) != (token_id is not None):
                raise ValueError("Sample only when all existing tokens have computed KV")
        for seq, token_id in zip(seqs, token_ids):
            seq.num_cached_tokens += seq.num_scheduled_tokens
            seq.num_scheduled_tokens = 0
            self.block_manager.publish(seq)
            if token_id is None:
                self.trace("prefill_chunk", [seq])
                continue
            seq.append_token(token_id)
            self.trace("token", [seq], sampled_token=token_id)
            capacity = len(self.block_manager.blocks) * self.block_manager.block_size
            limit = min(seq.max_model_length or capacity, capacity)
            if not self.enable_chunked_prefill:
                limit = min(limit, self.max_num_batched_tokens)
            reason = None
            if not seq.ignore_eos and token_id in self.eos:
                reason, seq.stop_reason = "eos", token_id
            elif token_id in seq.stop_token_ids:
                reason, seq.stop_reason = "stop_token", token_id
            elif seq.num_completion_tokens >= seq.max_tokens:
                reason = "max_tokens"
            elif len(seq) >= limit:
                reason = "max_model_length"
            if self.tokenizer is not None and (seq.stop or seq.stream_text):
                reason = update_text(seq, self.tokenizer, reason)
            if reason is not None:
                seq.status = SequenceStatus.FINISHED
                seq.finish_reason = reason
                self.block_manager.deallocate(seq)
                self.running.remove(seq)
                self.trace("finish", [seq])
