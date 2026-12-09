"""GPU 执行 + TP worker 的 RPC。

请求的生命周期完全由 Scheduler 掌握；ModelRunner 不记录任何"某个请求到哪一步了"
的状态（无状态执行器）。它持有的只有两类东西：
- KV cache 与 CUDA graph 这些"按形状/容量"分配的资源；
- 跨进程通信用的共享内存。

world_size > 1 时，rank 0 跑在主进程、其余 rank 跑在子进程里；rank 0 通过共享内存
把方法名和参数广播出去，所有 rank 各自执行同一个方法（模型被 TP 切分，必须都跑）。

文件内的阅读顺序建议（行号随注释增删会漂移，以下为当前版本）：
335-349（run：一步的闭环）→ 234-303（prepare_*：输入打包）→ 304-334（run_model：前向）
→ 228-233（_tensor）→ 173-227（KV cache 显存）→ 151-172（预热）
→ 351-399（CUDA graph）→ 30-150（进程与 IPC 框架）。
"""

import math
import pickle
from datetime import timedelta
from itertools import accumulate
from multiprocessing.shared_memory import SharedMemory

import torch
import torch.distributed as dist

from myvllm.engine.sequence import Sequence
from myvllm.engine.warmup import plan_warmup
from myvllm.layers.sampler import SamplerLayer, request_noise
from myvllm.models.factory import build_model
from myvllm.sampling_parameters import SamplingParams
from myvllm.utils.context import get_context, reset_context, set_context
from myvllm.utils.loader import load_weights_from_checkpoint


class ModelRunner:
    def __init__(self, config: dict, rank: int, event):
        self.config, self.rank, self.event = config, rank, event
        self.world_size = config["world_size"]
        self.block_size = config["block_size"]
        self.enforce_eager = config["enforce_eager"]
        self.closed = False
        self.shm = None
        self.kivi_cache = None
        self.graphs = {}
        self.short_graphs = {}
        self.short_context_limit = 0
        self.graph_vars = {}
        self.device = torch.device("cuda", rank)
        torch.cuda.set_device(self.device)
        # TP：只有 world_size > 1 才需要建进程组。单卡时整段跳过，也就不需要 init_method。
        if self.world_size > 1:
            dist.init_process_group(
                "nccl",
                config["init_method"],
                rank=rank,
                world_size=self.world_size,
                timeout=timedelta(seconds=config["distributed_timeout"]),
            )
        dtype = config["dtype"]
        self.dtype = (
            getattr(torch, dtype.removeprefix("torch.")) if isinstance(dtype, str) else dtype
        )
        if self.dtype not in {torch.float16, torch.bfloat16, torch.float32}:
            raise ValueError(f"Unsupported model dtype: {self.dtype}")
        # torch 的默认 dtype 是全局状态。这里临时切成模型 dtype 来构建参数，
        # 用完必须还原 —— 否则之后 tokenize 和创建 pinned 张量都会跟着变成半精度。
        old_dtype = torch.get_default_dtype()
        try:
            torch.set_default_dtype(self.dtype)
            self.model = build_model(config).to(self.device).eval()
        finally:
            # Never leave global defaults pointing at CUDA: tokenization and pinned
            # host tensor creation must continue to work after engine construction.
            torch.set_default_dtype(old_dtype)
        load_weights_from_checkpoint(self.model, config["model_name_or_path"])
        load_peak = torch.cuda.max_memory_allocated(self.device)
        self.weight_quantization_profile = None
        if config.get("weight_quantization") == "rtn":
            from myvllm.layers.rtn import quantize_model

            if self.dtype != torch.float16:
                raise ValueError("RTN W4A16 requires float16 model dtype")
            self.weight_quantization_profile = quantize_model(
                self.model, config["weight_group_size"]
            )
        elif config.get("weight_quantization") == "awq":
            from myvllm.layers.awq import load_quantized_model

            self.weight_quantization_profile = load_quantized_model(
                self.model,
                config["awq_checkpoint"],
                config["model_name_or_path"],
                config["weight_group_size"],
            )
        self.sampler = SamplerLayer()
        # Profile representative prefill/decode/mixed shapes before real KV
        # allocation, reserving transient activations and Graph workspace.
        self.warmup_model()
        torch.cuda.reset_peak_memory_stats(self.device)
        self.allocate_kv_cache()
        from myvllm.layers.rtn import model_weight_bytes

        self.memory_profile["dense_checkpoint_load_peak_bytes"] = load_peak
        self.memory_profile["model_weight_bytes"] = model_weight_bytes(self.model)
        self.memory_profile["weight_quantization"] = self.weight_quantization_profile
        self.memory_profile["weight_workspace_bytes"] = (
            self.weight_quantization_profile.get("shared_workspace_bytes", 0)
            if self.weight_quantization_profile
            else 0
        )
        # CUDA graph 只 capture decode 路径，而 decode 要读 k_cache/v_cache，
        # 所以必须在 KV cache 分配之后才能 capture。
        if not self.enforce_eager:
            allocated = torch.cuda.memory_allocated(self.device)
            self.capture_cudagraph()
            self.memory_profile["measured_graph_bytes"] = (
                torch.cuda.memory_allocated(self.device) - allocated
            )
        self.memory_profile["allocated_after_init_bytes"] = torch.cuda.memory_allocated(self.device)
        self.memory_profile["post_init_peak_bytes"] = torch.cuda.max_memory_allocated(self.device)
        # 共享内存：rank 0 创建，其他 rank 挂接，中间用 barrier 保证名字已存在。
        if self.world_size > 1:
            if rank == 0:
                self.shm = SharedMemory(
                    name=config["shm_name"], create=True, size=config["shm_bytes"]
                )
            dist.barrier()
            if rank != 0:
                self.shm = SharedMemory(name=config["shm_name"])

    def read_shm(self):
        """worker 侧：等 rank 0 的信号，然后从共享内存取一条 (方法名, 参数)。

        消息格式：前 4 字节是小端长度前缀，紧接着是 pickle 序列化的消息体。
        """
        # Idle time between user requests is unbounded. Collective operations have
        # their own timeout; engine.close() handles worker shutdown explicitly.
        self.event.wait()
        size = int.from_bytes(self.shm.buf[:4], "little")
        message = pickle.loads(bytes(self.shm.buf[4 : 4 + size]))
        # 读完立刻清掉信号，让下一次 read_shm 真正阻塞等待新消息。
        self.event.clear()
        return message

    def write_shm(self, method_name, args):
        """rank 0 侧：把一次调用写进共享内存，并叫醒所有 worker。

        参数里的 Sequence 会整个 pickle 过去（含完整 token_ids）—— 虽然只传最后一个
        token 更省，但被抢占的请求需要重算整段历史，worker 必须看到全部 token。
        """
        data = pickle.dumps((method_name, args), protocol=pickle.HIGHEST_PROTOCOL)
        if len(data) + 4 > self.shm.size:
            raise ValueError("Worker message exceeds shm_bytes; increase the IPC buffer size")
        # The previous run synchronizes through collective model execution. Events
        # are cleared after copying the message, before workers enter those collectives.
        self.shm.buf[:4] = len(data).to_bytes(4, "little")
        self.shm.buf[4 : 4 + len(data)] = data
        # self.event 只在 rank 0 上是"事件列表"（每个 worker 一个）；worker 上它是单个事件。
        # 这个方法只在 rank 0 被调用，所以这里一定是在遍历列表。
        for event in self.event:
            event.set()

    def call(self, method_name, *args):
        """统一的调用入口：rank 0 先广播，然后每个 rank 都本地执行一次。"""
        if self.world_size > 1 and self.rank == 0:
            self.write_shm(method_name, args)
        return getattr(self, method_name)(*args)

    def loop(self):
        """worker 进程的主循环：收一条消息就执行一条，直到 exit() 把 closed 置位。"""
        while not self.closed:
            method, args = self.read_shm()
            self.call(method, *args)

    def exit(self):
        """释放顺序有讲究：先丢引用，再关 IPC，最后清缓存。"""
        if self.closed:
            return
        self.closed = True
        self.graphs.clear()
        self.short_graphs.clear()
        self.graph_vars.clear()
        self.model = None
        self.kv_cache = None
        self.kivi_cache = None
        if self.shm is not None:
            self.shm.close()
            # 只有创建者有资格 unlink，否则别的引擎的共享内存会被误删。
            if self.rank == 0:
                self.shm.unlink()
            self.shm = None
        if dist.is_initialized():
            dist.destroy_process_group()
        torch.cuda.empty_cache()

    def warmup_model(self):
        """Measure token-heavy and sampling-heavy shapes before allocating real KV.

        All logical blocks alias one zero-valued physical block per layer. Writes
        are disabled, so long-history attention runs without a full-size cache or
        races. The temporary cache is excluded from the activation reservation.
        """
        torch.cuda.empty_cache()
        dummy = torch.zeros(
            2,
            self.config["num_layers"],
            1,
            self.block_size,
            self.config["num_kv_heads"] // self.world_size,
            self.config["head_dim"],
            dtype=self.dtype,
            device=self.device,
        )
        temporary_bytes = dummy.numel() * dummy.element_size()
        layers = [layer.self_attn.attention for layer in self.model.model.layers]
        saved = [(layer.k_cache, layer.v_cache) for layer in layers]
        eager = self.enforce_eager
        records = []
        graph_reserve = 0
        try:
            self.enforce_eager = True  # CUDA Graphs are captured after real KV allocation.
            for index, layer in enumerate(layers):
                layer.k_cache, layer.v_cache = dummy[0, index], dummy[1, index]
            planned = plan_warmup(self.config)
            cases = [(case, False) for case in planned]
            # Filtering sorts the vocabulary and seeded draws allocate FP32 noise.
            # Reserve their workspace at the largest sampled batch as well.
            cases.append(
                (max(planned, key=lambda case: (case.logit_rows, sum(case.queries))), True)
            )
            for case, filtered_sampling in cases:
                seqs = []
                for query, end, length in zip(case.queries, case.contexts, case.lengths):
                    params = (
                        SamplingParams(top_k=40, top_p=0.9, seed=0) if filtered_sampling else None
                    )
                    seq = Sequence([0] * length, self.block_size, params)
                    seq.num_cached_tokens = end - query
                    seq.num_scheduled_tokens = query
                    seq.block_table = [0] * seq.num_blocks
                    seqs.append(seq)
                torch.cuda.synchronize(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
                self.run(seqs, case.is_prefill, write_cache=False)
                torch.cuda.synchronize(self.device)
                records.append(
                    {
                        "name": case.name + ("_filtered_sampling" if filtered_sampling else ""),
                        "query_tokens": sum(case.queries),
                        "requests": len(case.queries),
                        "logit_rows": case.logit_rows,
                        "max_context": max(case.contexts),
                        "peak_allocated_bytes": torch.cuda.max_memory_allocated(self.device),
                    }
                )
            if not eager:
                # Graph pools and compiled persistent buffers are not predicted
                # by an eager decode peak. Capture against the temporary cache
                # to measure them before choosing the real KV capacity.
                torch.cuda.synchronize(self.device)
                baseline = torch.cuda.memory_allocated(self.device)
                torch.cuda.reset_peak_memory_stats(self.device)
                self.capture_cudagraph()
                torch.cuda.synchronize(self.device)
                graph_reserve = torch.cuda.max_memory_allocated(self.device) - baseline
        finally:
            self.graphs.clear()
            self.short_graphs.clear()
            self.graph_vars.clear()
            for layer, (k_cache, v_cache) in zip(layers, saved):
                layer.k_cache, layer.v_cache = k_cache, v_cache
            self.enforce_eager = eager
            del dummy
        torch.cuda.empty_cache()
        current = torch.cuda.memory_allocated(self.device)
        peak = max(record["peak_allocated_bytes"] for record in records)
        activation = max(0, peak - temporary_bytes - current)
        self.memory_profile = {
            "warmup_cases": records,
            "temporary_kv_bytes": temporary_bytes,
            "activation_reserve_bytes": activation,
            "graph_reserve_bytes": graph_reserve,
        }

    def allocate_kv_cache(self):
        """量出能装多少块 KV，并一次性开出一整块大张量，再切片挂到各层。"""
        free, total = torch.cuda.mem_get_info(self.device)
        # Budget minus occupied GPU memory, measured transient activation
        # reservation and optional Graph pool/buffers reservation.
        # Utilization is a fraction of total GPU memory, including model weights.
        available = total * self.config["gpu_memory_utilization"] - (total - free)
        available -= self.memory_profile["activation_reserve_bytes"]
        available -= self.memory_profile["graph_reserve_bytes"]
        # TP 下每张卡只存 1/world_size 的 KV 头。
        heads = self.config["num_kv_heads"] // self.world_size
        # 单个 KV 块的字节数，与下面 kv_cache 张量里一个块的形状严格对应。
        block_bytes = (
            2
            * self.config["num_layers"]
            * self.block_size
            * heads
            * self.config["head_dim"]
            * self.dtype.itemsize
        )
        if self.config.get("kv_cache_quantization") == "kivi":
            from myvllm.layers.kivi import cache_layout

            _, staging_bytes, block_bytes = cache_layout(self.config, self.dtype)
            available -= staging_bytes
        count = int(available // block_bytes)
        # 配置里的上限是个可选的封顶值（便于测试时压小规模）。
        if self.config.get("max_cached_blocks") is not None:
            count = min(count, self.config["max_cached_blocks"])
        # 各 rank 的显存余量可能不同，取最小值保证所有 rank 用同一套 block_id。
        # 否则 rank 0 发出去的 block_table 在别的 rank 上会指向不存在的块。
        if self.world_size > 1:
            value = torch.tensor(count, dtype=torch.long, device=self.device)
            dist.all_reduce(value, op=dist.ReduceOp.MIN)
            count = value.item()
        if count < 1:
            raise RuntimeError("Insufficient GPU memory for one KV block")
        # 回写 config：llm_engine 接下来要用它构造 Scheduler/BlockManager。
        # 这就是为什么 llm_engine 必须先建 ModelRunner 再建 Scheduler。
        self.config["max_cached_blocks"] = count
        self.memory_profile.update(
            gpu_total_bytes=total,
            budget_bytes=int(total * self.config["gpu_memory_utilization"]),
            kv_blocks=count,
            kv_bytes=count * block_bytes,
        )
        if self.config.get("kv_cache_quantization") == "kivi":
            from myvllm.layers.kivi import KiviCache, LayerKiviCache

            self.kivi_cache = KiviCache(self.config, self.dtype, self.device, count)
            self.kv_cache = None
            for index, layer in enumerate(self.model.model.layers):
                layer.self_attn.attention.kivi_cache = LayerKiviCache(self.kivi_cache, index)
            self.memory_profile.update(
                kv_bytes=self.kivi_cache.nbytes,
                kv_quantization="kivi_paged",
                kv_bits=self.config["kv_cache_bits"],
                kv_staging_pages=self.kivi_cache.staging_pages,
                kv_packed_bytes=self.kivi_cache.packed.numel(),
                kv_metadata_dtype=self.config["kv_cache_metadata_dtype"],
                kv_direct_write=self.kivi_cache.direct,
                kv_metadata_bytes=(self.kivi_cache.k_meta.numel() + self.kivi_cache.v_meta.numel())
                * self.kivi_cache.k_meta.element_size()
                + self.kivi_cache.auxiliary_bytes,
                kv_staging_bytes=self.kivi_cache.floating.numel() * self.dtype.itemsize,
            )
            return
        # 一次性分配。形状含义：(K/V, 层, 物理块号, 块内偏移, KV头, head_dim)。
        # 注意第 3 维就是 BlockManager 发放的 block_id —— 编号即地址。
        self.kv_cache = torch.empty(
            2,
            self.config["num_layers"],
            count,
            self.block_size,
            heads,
            self.config["head_dim"],
            dtype=self.dtype,
            device=self.device,
        )
        # 切片而非拷贝：每一层拿到的是同一块内存的视图，所以只占一份显存。
        for index, layer in enumerate(self.model.model.layers):
            layer.self_attn.attention.k_cache = self.kv_cache[0, index]
            layer.self_attn.attention.v_cache = self.kv_cache[1, index]

    def _tensor(self, values, dtype=torch.long):
        """CPU 列表 → GPU 张量。用 pinned 内存 + 非阻塞拷贝，让 H2D 走异步传输。"""
        return torch.tensor(values, dtype=dtype, device="cpu", pin_memory=True).to(
            self.device, non_blocking=True
        )

    def prepare_prefill(self, seqs):
        """Pack new query tokens with absolute positions and paged KV history.

        Without block tables (warmup), use dense full-prefill attention. Chunked
        and mixed batches supply context lengths and block tables to read KV.
        """
        ids, positions, slots, boundaries, ends, counts = [], [], [], [0], [], []
        paged = (
            self.config["enable_chunked_prefill"] or self.config.get("enable_prefix_caching", False)
        ) and all(seq.block_table for seq in seqs)
        for seq in seqs:
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens or (len(seq) - start)
            end = start + count
            if not paged and start:
                raise ValueError("Cached prefill requires chunked paged attention")
            ids.extend(seq.token_ids[start:end])
            positions.extend(range(start, end))
            boundaries.append(boundaries[-1] + count)
            ends.append(end)
            counts.append(count)
            if seq.block_table:
                slots.extend(
                    seq.block_table[i // self.block_size] * self.block_size + i % self.block_size
                    for i in range(start, end)
                )
        tables = None
        if paged:
            width = max(len(seq.block_table) for seq in seqs)
            tables = [seq.block_table + [-1] * (width - len(seq.block_table)) for seq in seqs]
        lengths = self._tensor(boundaries, torch.int32)
        set_context(
            True,
            cu_seqlens_q=lengths,
            cu_seqlens_k=self._tensor([0] + list(accumulate(ends)), torch.int32)
            if paged
            else lengths,
            max_seqlen_q=max(counts),
            max_seqlen_k=max(ends),
            slot_mapping=self._tensor(slots) if slots else None,
            context_lens=self._tensor(ends, torch.int32) if paged else None,
            block_tables=self._tensor(tables, torch.int32) if paged else None,
            positions=self._tensor(positions),
        )
        return self._tensor(ids)

    def prepare_decode(self, seqs):
        """decode 每序列只喂 1 个 token（最后一个），但要读回它全部的 KV 历史。

        与 prepare_prefill 的关键差异：prefill 每条序列贡献 L_i 行、长短不一，只能用
        varlen；decode 每条序列恒贡献 1 行，token 这一维天然规整，于是 input_ids /
        positions / context_lens 都是普通的 [B] 形状，不需要任何 padding。
        这里唯一还要补成矩形的是 block_table —— 它的列数（该序列占几个块 =
        ceil(len/block_size)）仍然随序列变化。
        """
        # kernel 按 block_tables[b, block] 做二维查表，行距必须是编译期常量，
        # 所以块数少的序列要补到同样的列宽。空位填 -1：kernel 只会遍历到
        # context_len 覆盖的那些块，被 mask 掉的 -1 不会被当成真实块使用。
        width = max(len(seq.block_table) for seq in seqs)
        tables = [seq.block_table + [-1] * (width - len(seq.block_table)) for seq in seqs]
        # last_token（序列最后一个 token）的槽位 = 尾块物理基址 + 块内下标。
        # 注意它已经在 token_ids 里、也已经计入 num_tokens，此步只是补写它尚未写入的
        # KV，而不是给某个还没进序列的新 token 找位置。
        # last_block_num_tokens 是"尾块里装了几个"，减 1 才换算成 0 基的块内下标。
        slots = [
            seq.block_table[-1] * self.block_size + seq.last_block_num_tokens - 1 for seq in seqs
        ]
        set_context(
            False,
            slot_mapping=self._tensor(slots),
            # attention 靠它决定每个序列能看多长的历史。
            context_lens=self._tensor([len(seq) for seq in seqs]),
            max_seqlen_k=max(len(seq) for seq in seqs),
            block_tables=self._tensor(tables, torch.int32),
            positions=self._tensor([len(seq) - 1 for seq in seqs]),
        )
        return self._tensor([seq.last_token for seq in seqs])

    @torch.inference_mode()
    def run_model(self, input_ids, is_prefill):
        """真正的前向。decode 且未强制 eager 时走 CUDA graph，否则直接跑。"""
        if is_prefill or self.enforce_eager:
            hidden = self.model(input_ids)
        else:
            # CUDA graph 是固定形状的，只能 capture 有限几档。取"最小的能容纳当前 batch
            # 的那一档"，不足的部分用 padding 车道补满。
            batch = input_ids.size(0)
            graph_size = next(size for size in self.graph_bs if size >= batch)
            context, values = get_context(), self.graph_vars
            # Reset ALL padding lanes, including those used by a previous larger
            # batch. A -1 slot prevents dummy requests from overwriting real KV.
            values["input_ids"].zero_()
            values["positions"].zero_()
            values["slot_mapping"].fill_(-1)
            values["context_lens"].zero_()
            values["block_tables"].fill_(-1)
            values["input_ids"][:batch].copy_(input_ids)
            values["positions"][:batch].copy_(context.positions)
            values["slot_mapping"][:batch].copy_(context.slot_mapping)
            values["context_lens"][:batch].copy_(context.context_lens)
            # 列宽按真实需求拷贝：比 capture 时的 width 窄，省掉无谓的搬运。
            values["block_tables"][:batch, : context.block_tables.size(1)].copy_(
                context.block_tables
            )
            short = self.short_graphs.get(graph_size)
            graph = (
                short
                if short is not None and (context.max_seqlen_k <= self.short_context_limit)
                else self.graphs[graph_size]
            )
            graph.replay()
            # outputs 是整个 capture 尺寸的缓冲，只取前 batch 行是真实结果。
            hidden = values["outputs"][:batch]
        indices = get_context().logit_indices
        if indices is not None and indices.numel() == 0:
            # KV/backbone computation is still required, but no vocabulary
            # projection or TP logits gather is needed for intermediate chunks.
            return None
        return self.model.compute_logits(hidden)

    @torch.inference_mode()
    def run(self, seqs, is_prefill, kv_state=None, *, write_cache=True):
        """一次完整的执行：打包输入 → 前向 → 采样。"""
        try:
            ids = self.prepare_prefill(seqs) if is_prefill else self.prepare_decode(seqs)
            ready, rows, offset = [], [], 0
            for i, seq in enumerate(seqs):
                count = seq.num_scheduled_tokens or len(seq) - seq.num_cached_tokens
                offset += count if is_prefill else 1
                if seq.num_cached_tokens + count == len(seq):
                    ready.append(i)
                    rows.append(offset - 1)
            context = get_context()
            # Every TP rank makes the same selection before entering LM Head's
            # collective. Pure decode/all-ready prefill retain the fast path.
            if len(ready) != len(seqs):
                context.logit_indices = self._tensor(rows)
            if not write_cache and context.slot_mapping is not None:
                # Memory warmup uses shared zero-valued dummy cache blocks.
                # Disable writes to avoid races between aliased logical blocks.
                context.slot_mapping.fill_(-1)
            quantized = getattr(self, "kivi_cache", None) if write_cache else None
            if quantized is not None:
                from myvllm.engine.kivi_pages import step_plan

                writes, live, protected = step_plan(
                    seqs,
                    is_prefill,
                    self.block_size,
                    self.config["kv_cache_residual_tokens"],
                    kv_state,
                )
                quantized.prepare(writes, live, protected, context.slot_mapping)
            logits = self.run_model(ids, is_prefill)
            if quantized is not None:
                quantized.finish(protected)
            # 只有 rank 0 采样。TP 各 rank 的 hidden state 经过 all_reduce 后是一致的，
            # 多处采样既浪费又会引入不一致的风险。其他 rank 返回 None 即可。
            if self.rank == 0:
                # Intermediate chunks do not sample or consume random numbers.
                results = [None] * len(seqs)
                if ready:
                    requests = [seqs[i] for i in ready]
                    temperature = self._tensor([s.temperature for s in requests], torch.float32)
                    options = {}
                    if all(s.temperature == 0 for s in requests):
                        options["all_greedy"] = True
                    else:
                        if any(s.top_k != -1 for s in requests):
                            options["top_k"] = self._tensor(
                                [min(s.top_k, logits.shape[-1]) for s in requests]
                            )
                        if any(s.top_p < 1 for s in requests):
                            options["top_p"] = self._tensor(
                                [s.top_p for s in requests], torch.float32
                            )
                        noise = request_noise(logits, requests)
                        if noise is not None:
                            options["noise"] = noise
                    sampled = self.sampler(logits, temperature, **options).tolist()
                    for i, token in zip(ready, sampled):
                        results[i] = token
                return results
            return None
        finally:
            # context 是模块级全局变量，用完必须清掉，否则下次可能读到上一次的脏数据。
            reset_context()

    @torch.inference_mode()
    def capture_cudagraph(self):
        """把 decode 路径 capture 成若干固定尺寸的 CUDA graph，省掉 kernel launch 开销。

        decode 每步只处理很少的 token，属于 launch-bound 场景，graph 的收益最大；
        prefill 形状多变且本身计算量大，所以不进 graph（见 run_model 的分支）。
        """
        maximum = min(self.config["max_num_sequences"], self.config["max_num_batched_tokens"])
        # block_tables 的列宽上界：序列最长时可能占用的块数。
        width = math.ceil(self.config["max_model_length"] / self.block_size)
        # 几档离散的 batch 尺寸：小批量给细粒度（1/2/4/8），大批量按 16 递增。
        self.graph_bs = sorted(
            {size for size in [1, 2, 4, 8, *range(16, maximum + 1, 16), maximum] if size <= maximum}
        )
        # 所有 graph 共用同一套输入缓冲和输出缓冲（按最大尺寸开一次）。
        values = dict(
            input_ids=torch.zeros(maximum, dtype=torch.long, device=self.device),
            positions=torch.zeros(maximum, dtype=torch.long, device=self.device),
            slot_mapping=torch.full((maximum,), -1, dtype=torch.long, device=self.device),
            context_lens=torch.zeros(maximum, dtype=torch.long, device=self.device),
            block_tables=torch.full((maximum, width), -1, dtype=torch.int32, device=self.device),
            outputs=torch.empty(
                maximum, self.config["hidden_size"], dtype=self.dtype, device=self.device
            ),
        )
        pool = None
        try:
            # 从大到小 capture：先建最大的那个 graph，把它的内存池拿来给后面所有
            # 小尺寸 graph 复用（graph 的内存池不能中途扩容，只能大池子套小图）。
            for size in reversed(self.graph_bs):
                set_context(
                    False,
                    slot_mapping=values["slot_mapping"][:size],
                    context_lens=values["context_lens"][:size],
                    block_tables=values["block_tables"][:size],
                    positions=values["positions"][:size],
                )
                graph = torch.cuda.CUDAGraph()
                # capture 之前先 eager 跑一次：让 kernel 完成编译/autotune，
                # 否则这些一次性动作会被录进图里，回放时行为不对。
                values["outputs"][:size].copy_(self.model(values["input_ids"][:size]))
                torch.cuda.synchronize(self.device)
                with torch.cuda.graph(graph, pool=pool):
                    values["outputs"][:size].copy_(self.model(values["input_ids"][:size]))
                pool = graph.pool() if pool is None else pool
                self.graphs[size] = graph
            cache = self.kivi_cache
            if cache is not None and cache.direct and width * self.block_size >= 512:
                # A short-context graph omits the split reduction node entirely.
                # Both graph families share buffers/pool and are replayed serially.
                self.short_context_limit = max(
                    256, math.ceil(width * self.block_size / (16 * 64)) * 64
                )
                cache.split_decode = False
                for size in reversed(self.graph_bs):
                    if size > 4:
                        continue
                    set_context(
                        False,
                        slot_mapping=values["slot_mapping"][:size],
                        context_lens=values["context_lens"][:size],
                        block_tables=values["block_tables"][:size],
                        positions=values["positions"][:size],
                    )
                    values["outputs"][:size].copy_(self.model(values["input_ids"][:size]))
                    torch.cuda.synchronize(self.device)
                    graph = torch.cuda.CUDAGraph()
                    with torch.cuda.graph(graph, pool=pool):
                        values["outputs"][:size].copy_(self.model(values["input_ids"][:size]))
                    self.short_graphs[size] = graph
        finally:
            if self.kivi_cache is not None:
                self.kivi_cache.split_decode = True
            reset_context()
        # 保存给 run_model 在 replay 前填数据用。
        self.graph_vars = values
