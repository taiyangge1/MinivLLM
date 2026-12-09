import torch
import torch.nn as nn
import triton
import triton.language as tl

from myvllm.utils import get_context


@triton.jit
def store_kvcache_kernel(
    key_ptr,  # pointer to what we want to store
    value_ptr,
    k_cache_ptr,  # pointer to where we want to store
    v_cache_ptr,
    slot_mapping_ptr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
):
    """把这一步算出来的 K/V，按 slot_mapping 散落写进分页 KV cache。

    Grid: (num_tokens, num_kv_heads) —— 一个 program 负责 (某个 token, 某个 kv 头)
    的整个 head_dim 向量。
    源张量是稠密的 (num_tokens, num_kv_heads, head_dim)，目标是分页的
    (num_blocks, block_size, num_kv_heads, head_dim)。

    这个 kernel 存在的唯一理由：同一个 token 在源里是"第 token_idx 行"（连续），
    在目标里却是"第 block_idx 块的第 block_offset 行"，两者的对应关系由页表决定，
    没法用一次 copy 表达。prefill 和 decode 共用这条写入路径。
    """
    token_idx = tl.program_id(0)  # 第几个 token（扁平拼接后的绝对行号）

    # slot = 全局槽位编号 = 物理块号 * block_size + 块内偏移，正是 model_runner 里
    # prepare_prefill / prepare_decode 算出来的那个值。这里做逆运算解回两级。
    slot_idx = tl.load(slot_mapping_ptr + token_idx)

    # -1 是哨兵：CUDA graph 的 padding 车道、以及 warmup 时没有 block_table 的假序列，
    # 都会拿到 -1。直接返回，等于"这个位置不写"。
    if slot_idx == -1:
        return

    block_idx = slot_idx // block_size  # 物理块号
    block_offset = slot_idx % block_size  # 块内偏移

    head_idx = tl.program_id(1)  # 第几个 kv 头

    # 源张量 (num_tokens, num_kv_heads, head_dim) 的行优先展开
    head_offsets = tl.arange(0, head_dim)  # [0, 1, ..., head_dim-1]
    # 例：token_idx=5, head_idx=3, num_kv_heads=8, head_dim=128
    #     input_offset = 5*8*128 + 3*128 + [0..127]
    #                  = 5120 + 384 + [0..127] = [5504, ..., 5631]
    input_offset = (
        token_idx * num_kv_heads * head_dim  # 跳过前面所有 token
        + head_idx * head_dim  # 跳过前面的头
        + head_offsets
    )

    # 目标张量 (num_blocks, block_size, num_kv_heads, head_dim) 的行优先展开。
    # 与 input_offset 的唯一区别：这里是"块号 + 块内偏移"两级，源里是"token 序号"
    # 一级 —— 页表映射就发生在这个替换上。
    cache_offset = (
        block_idx * block_size * num_kv_heads * head_dim  # 跳过前面的块
        + block_offset * num_kv_heads * head_dim  # 跳过块内前面的位置
        + head_idx * head_dim  # 跳过前面的头
        + head_offsets
    )

    key = tl.load(key_ptr + input_offset)
    value = tl.load(value_ptr + input_offset)

    # store into cache
    tl.store(k_cache_ptr + cache_offset, key)
    tl.store(v_cache_ptr + cache_offset, value)


def store_kvcache(
    key: torch.Tensor,
    value: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    slot_mapping: torch.Tensor,
    block_size: int,
):
    """
    Store key-value pairs into paged cache.

    Args:
        key: (num_tokens, num_kv_heads, head_dim)
        value: (num_tokens, num_kv_heads, head_dim)
        k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        slot_mapping: (num_tokens,) - maps each token to a cache slot
        block_size: number of tokens per block
    """
    num_tokens, num_kv_heads, head_dim = key.shape

    # Make contiguous if needed
    if not key.is_contiguous():
        key = key.contiguous()
    if not value.is_contiguous():
        value = value.contiguous()

    assert k_cache.shape == v_cache.shape, "K and V cache shapes must match"
    assert slot_mapping.numel() == num_tokens, "Slot mapping size must match number of tokens"

    grid = (num_tokens, num_kv_heads)
    # launch num_tokens x num_kv_heads threads
    store_kvcache_kernel[grid](
        key,  # tensors are automatically converted to pointers by triton
        value,
        k_cache,
        v_cache,
        slot_mapping,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
    )


@triton.jit
def flash_attention_varlen_kernel(
    Q,
    K,
    V,
    Output,
    cu_seqlens_q_ptr,
    scale,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OutputScale=None,
    SCALE_OUTPUT: tl.constexpr = False,
):
    """prefill 的 flash attention：一次算一条序列的一段 query 行。

    Grid: (cdiv(max_seq_len, BLOCK_M), num_heads, num_seqs)。
    注意第 2 维直接就是"第几条序列"—— varlen 能免掉 padding 的根本原因就在这里：
    序列维是 grid 的一维，不需要从张量形状反推边界，也不需要补齐到等长。

    Q/K/V 都是扁平拼接的 (total_tokens, heads, head_dim)，靠 cu_seqlens 切分。
    块内所有下标（offs_m / offs_n）都是**序列内相对下标**，要加 seq_start
    才变成扁平数组里的绝对行号。
    """
    start_m = tl.program_id(0)  # 本条序列内第几个 query 块
    off_h = tl.program_id(1)  # 第几个 q 头
    seq_idx = tl.program_id(2)  # 第几条序列

    # GQA：多个 q 头共享一个 kv 头，用整除做连续分组映射（不是交错）。
    # 例：num_heads=32, num_kv_heads=8 → 每 4 个 q 头共用 1 个 kv 头。
    kv_head_idx = off_h // (num_heads // num_kv_heads)

    # 本条序列在扁平数组里的起止行号
    seq_start = tl.load(cu_seqlens_q_ptr + seq_idx)
    seq_end = tl.load(cu_seqlens_q_ptr + seq_idx + 1)
    seq_len = seq_end - seq_start

    # grid 的第 0 维是按 max_seq_len 开的，短序列的后几块整个落在序列之外，直接退出。
    if start_m * BLOCK_M >= seq_len:
        return

    offs_m = start_m * BLOCK_M + tl.arange(0, BLOCK_M)  # 序列内相对行号
    offs_d = tl.arange(0, head_dim)

    # Q: (total_tokens, num_heads, head_dim) 行优先展开
    q_ptrs = (
        Q
        + (seq_start + offs_m[:, None]) * num_heads * head_dim
        + off_h * head_dim
        + offs_d[None, :]
    )

    mask_m = offs_m < seq_len  # 块内越过序列末尾的行
    q = tl.load(q_ptrs, mask=mask_m[:, None], other=0.0)

    # online softmax 的三个累加器，每个 query 行各一套：
    #   l_i：已见过位置的 exp 之和（分母）
    #   m_i：已见过的最大 score，只用于数值稳定，初始 -inf
    #   acc：未归一化的加权 V 之和（分子）
    l_i = tl.zeros([BLOCK_M], dtype=tl.float32)
    m_i = tl.zeros([BLOCK_M], dtype=tl.float32) - 1e10
    acc = tl.zeros([BLOCK_M, head_dim], dtype=tl.float32)

    # 只在本序列范围内扫 K/V
    num_blocks = tl.cdiv(seq_len, BLOCK_N)

    for block_n in range(num_blocks):
        start_n = block_n * BLOCK_N
        offs_n = start_n + tl.arange(0, BLOCK_N)  # 序列内相对列号

        mask_n = offs_n < seq_len

        # K: (total_tokens, num_kv_heads, head_dim)，这里取成 (head_dim, BLOCK_N)
        k_ptrs = (
            K
            + (seq_start + offs_n[None, :]) * num_kv_heads * head_dim
            + kv_head_idx * head_dim
            + offs_d[:, None]
        )

        k = tl.load(k_ptrs, mask=mask_n[None, :], other=0.0)

        # QK^T - shape (BLOCK_M, BLOCK_N)
        qk = tl.dot(q, k, input_precision="ieee")
        qk = qk * scale

        # 因果 mask：只允许看自己和之前的列。
        # 两边都加了 seq_start，其实是同一个常量、可以约掉，等价于 offs_m >= offs_n。
        # 关键：offs_m / offs_n 都是序列内相对量，mask_n 又挡住了越界列，所以这个
        # mask 顺带保证了**不会跨序列**，不需要额外的隔离掩码 —— 这正是 [B, L]
        # padding 式实现必须多带一个 padding mask 的原因。
        mask_causal = (offs_m[:, None] + seq_start) >= (offs_n[None, :] + seq_start)
        qk = tl.where(mask_causal & mask_n[None, :], qk, -1e10)

        # online softmax：换了新最大值 m_i_new 之后，旧的 acc 和 l_i 必须按
        # alpha = exp(m_old - m_new) 缩回去，才能和新块的结果相加。
        m_ij = tl.max(qk, axis=1)
        m_i_new = tl.maximum(m_i, m_ij)
        alpha = tl.exp(m_i - m_i_new)
        p = tl.exp(qk - m_i_new[:, None])

        acc = acc * alpha[:, None]  # 第一轮 m_i = -1e10 → alpha≈0，旧值自然清零

        # V: (total_tokens, num_kv_heads, head_dim) → (BLOCK_N, head_dim)
        v_ptrs = (
            V
            + (seq_start + offs_n[:, None]) * num_kv_heads * head_dim
            + kv_head_idx * head_dim
            + offs_d[None, :]
        )
        v = tl.load(v_ptrs, mask=mask_n[:, None], other=0.0)

        # tl.dot 要求两个操作数同 dtype，而 p 是 fp32，所以这里降回 v 的精度
        acc = acc + tl.dot(p.to(v.dtype), v, input_precision="ieee")

        l_i = l_i * alpha + tl.sum(p, axis=1)
        m_i = m_i_new

    # 归一化。合法行（offs_m < seq_len）的 l_i 恒 > 0 —— 每行至少能看到自己，
    # 所以这里不需要 eps 兜底。对比 decode kernel 就不得不加，因为那边存在
    # 整行都无效的 padding 车道。
    acc = acc / l_i[:, None]

    # 写回 (total_tokens, num_heads, head_dim)；padding 行用 mask_m 挡住
    o_ptrs = (
        Output
        + (seq_start + offs_m[:, None]) * num_heads * head_dim
        + off_h * head_dim
        + offs_d[None, :]
    )
    if SCALE_OUTPUT:
        inverse = tl.load(OutputScale + off_h * head_dim + offs_d).to(tl.float32)
        acc = acc.to(Output.dtype.element_ty).to(tl.float32) * inverse[None, :]
    tl.store(o_ptrs, acc.to(Output.dtype.element_ty), mask=mask_m[:, None])


def flash_attention_prefill(
    q: torch.Tensor,
    k: torch.Tensor,
    v: torch.Tensor,
    cu_seqlens: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    max_seq_len: int | None = None,
    output_scales=None,
) -> torch.Tensor:
    """
    Optimized Flash Attention for prefill phase with variable-length sequences.

    Args:
        q: (total_tokens, num_heads, head_dim)
        k: (total_tokens, num_kv_heads, head_dim)
        v: (total_tokens, num_kv_heads, head_dim)
        cu_seqlens: cumulative sequence lengths
        scale: attention scale factor

    Returns:
        output: (total_tokens, num_heads, head_dim)
    """
    # Make tensors contiguous
    q = q.contiguous()
    k = k.contiguous()
    v = v.contiguous()

    # Allocate output
    output = torch.empty_like(q)

    # Conservative block sizes to avoid OOM on shared memory
    # Shared memory usage ~ BLOCK_M * BLOCK_N * 4 bytes (for float32 attention scores)
    # + BLOCK_M * head_dim * 4 (for Q)
    # + BLOCK_N * head_dim * 4 (for K, V)
    # Want to keep total < 48KB for most GPUs

    if head_dim <= 64:
        BLOCK_M = 64
        BLOCK_N = 64
    elif head_dim <= 128:
        BLOCK_M = 32
        BLOCK_N = 32
    else:
        BLOCK_M = 16
        BLOCK_N = 16

    # Number of sequences
    num_seqs = cu_seqlens.shape[0] - 1

    # Find max sequence length to determine grid size
    if max_seq_len is None:
        # Standalone callers may omit metadata; engine callers avoid this sync.
        cu_seqlens_cpu = cu_seqlens.cpu()
        max_seq_len = (cu_seqlens_cpu[1:] - cu_seqlens_cpu[:-1]).max().item()

    # Calculate grid dimensions - launch all kernels at once
    grid = (triton.cdiv(max_seq_len, BLOCK_M), num_heads, num_seqs)

    flash_attention_varlen_kernel[grid](
        q,
        k,
        v,
        output,
        cu_seqlens,
        scale,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        BLOCK_M=BLOCK_M,
        BLOCK_N=BLOCK_N,
        OutputScale=output_scales,
        SCALE_OUTPUT=output_scales is not None,
    )

    return output


@triton.jit
def paged_attention_decode_kernel(
    output_ptr,
    query_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    context_lens_ptr,
    scale: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    max_num_blocks: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OutputScale=None,
    SCALE_OUTPUT: tl.constexpr = False,
):
    """decode 的 attention：从分页 cache 现查现读历史，一次算 1 个 token 的 1 个 q 头。

    Grid: (batch_size, num_heads) —— 比 prefill kernel 少一维。decode 每条序列只
    贡献 1 行 query，"序列"和"query 行"是同一个东西，不必再分段。

    与 prefill kernel 的三个关键差异：
    1. K/V 不在手里，要按 block_tables 从分页 cache 里查出来；
    2. query 只有一行，所以不用 tl.dot，手写点积更划算；
    3. acc 是 1 维 [head_dim]，而不是 [BLOCK_M, head_dim]。

    block table 是**逐 token** 查的，不是逐 chunk：一个 chunk 可以横跨任意多个
    物理块，BLOCK_N 和 block_size 之间没有任何关系。每个 lane 自己解析自己的位置：

        token t  ->  block_tables[batch, t // block_size]，块内偏移 t % block_size
    """
    batch_idx = tl.program_id(0)  # 第几条序列
    head_idx = tl.program_id(1)  # 第几个 q 头

    # GQA：和 prefill kernel 用同一套整除映射，保证两边看到的 kv 头一致
    kv_head_idx = head_idx // (num_heads // num_kv_heads)

    # 该序列要看的全部历史长度（= len(seq)，包含本步刚写进 cache 的那个 token）
    context_len = tl.load(context_lens_ptr + batch_idx)

    # Q: (batch_size, num_heads, head_dim)，本 program 只取一行
    offs_d = tl.arange(0, head_dim)
    q_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    q = tl.load(query_ptr + q_offset)

    # 与 prefill 相同的 online softmax 三件套，只是每套都退化成一维
    acc = tl.zeros([head_dim], dtype=tl.float32)
    l_i = 0.0
    m_i = -1e10

    max_chunks = tl.cdiv(context_len, BLOCK_N)

    for chunk_idx in range(max_chunks):
        token_start = chunk_idx * BLOCK_N

        if token_start < context_len:
            # 本 chunk 覆盖的逻辑位置（序列内的 token 下标，不是块号）
            offs_n = token_start + tl.arange(0, BLOCK_N)
            logical_block = offs_n // block_size  # 逻辑块号 = 第几个块
            # 注意：physical_block * block_size 已经把基址推到了块开头，
            # 所以这里要加的是**块内**偏移，而不是全局 token 下标。
            offs_in_block = offs_n % block_size

            # 两级有效性：在 context_len 之内，且逻辑块号没超出表的列宽
            in_range = (offs_n < context_len) & (logical_block < max_num_blocks)

            # 每个 lane 查一次表。查出来的 -1 是 prepare_decode 补出来的空位。
            # 一个 chunk 可以横跨好几个块，而这些块在显存里未必相邻。
            physical_block = tl.load(
                block_tables_ptr + batch_idx * max_num_blocks + logical_block,
                mask=in_range,
                other=-1,
            )
            valid = in_range & (physical_block != -1)
            # mask 只屏蔽结果，地址算术照样会执行。若让无效 lane 保留 -1，
            # 会算出负偏移而越界读，所以把它们的块号掰回块 0。
            physical_block = tl.where(valid, physical_block, 0).to(tl.int64)

            # cache: (num_blocks, block_size, num_kv_heads, head_dim)
            kv_offset = (
                physical_block[None, :] * (block_size * num_kv_heads * head_dim)
                + offs_in_block[None, :] * (num_kv_heads * head_dim)
                + kv_head_idx * head_dim
                + offs_d[:, None]
            )

            k = tl.load(k_cache_ptr + kv_offset, mask=valid[None, :], other=0.0)
            k = tl.cast(k, tl.float32)
            # q 只有一行，没必要用 tl.dot：逐列点积再按列求和即可
            score = tl.sum(q[:, None] * k, axis=0) * scale
            qk = tl.where(valid, score, -1e10)

            m_ij = tl.max(qk)
            m_i_new = tl.maximum(m_i, m_ij)
            alpha = tl.exp(m_i - m_i_new)
            p = tl.exp(qk - m_i_new)

            acc = acc * alpha
            l_i = l_i * alpha

            v = tl.load(v_cache_ptr + kv_offset, mask=valid[None, :], other=0.0)
            v = tl.cast(v, tl.float32)
            weight = tl.where(valid, p, 0.0)
            acc = acc + tl.sum(weight[None, :] * v, axis=1)
            l_i = l_i + tl.sum(weight)

            m_i = m_i_new

    # 这里必须兜底 eps：CUDA graph 的 padding 车道 context_len = 0，上面的循环一次
    # 都不会进，l_i 保持 0，直接相除会得到 NaN。max(l_i, 1e-20) 让这些车道输出全 0。
    output = acc / tl.maximum(l_i, 1e-20)

    output_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    if SCALE_OUTPUT:
        inverse = tl.load(OutputScale + head_idx * head_dim + offs_d).to(tl.float32)
        output = output.to(output_ptr.dtype.element_ty).to(tl.float32) * inverse
    tl.store(output_ptr + output_offset, output)


def paged_attention_decode(
    query: torch.Tensor,
    k_cache: torch.Tensor,
    v_cache: torch.Tensor,
    block_tables: torch.Tensor,
    context_lens: torch.Tensor,
    scale: float,
    num_heads: int,
    num_kv_heads: int,
    head_dim: int,
    block_size: int,
    output_scales=None,
) -> torch.Tensor:
    """
    Compute attention in decode mode using paged KV cache.

    Args:
        query: (batch_size, num_heads, head_dim)
        k_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        v_cache: (num_blocks, block_size, num_kv_heads, head_dim)
        block_tables: (batch_size, max_num_blocks)
        context_lens: (batch_size,)
        scale: attention scale factor

    Returns:
        output: (batch_size, num_heads, head_dim)
    """
    batch_size = query.shape[0]
    max_num_blocks = block_tables.shape[1]

    # Make contiguous
    query = query.contiguous()

    output = torch.empty_like(query)

    # Chunk size for processing KV tokens
    BLOCK_N = 64 if head_dim <= 128 else 32

    grid = (batch_size, num_heads)

    paged_attention_decode_kernel[grid](
        output,
        query,
        k_cache,
        v_cache,
        block_tables,
        context_lens,
        scale=scale,
        num_heads=num_heads,
        num_kv_heads=num_kv_heads,
        head_dim=head_dim,
        block_size=block_size,
        max_num_blocks=max_num_blocks,
        BLOCK_N=BLOCK_N,
        OutputScale=output_scales,
        SCALE_OUTPUT=output_scales is not None,
    )

    return output


@triton.jit
def paged_attention_prefill_kernel(
    Q,
    KCache,
    VCache,
    Output,
    CuQ,
    ContextLens,
    BlockTables,
    scale: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    table_width: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    OutputScale=None,
    SCALE_OUTPUT: tl.constexpr = False,
):
    """Chunk queries attend to cached prefix plus current chunk with causal offset."""
    tile, head, seq = tl.program_id(0), tl.program_id(1), tl.program_id(2)
    q_start = tl.load(CuQ + seq)
    q_len = tl.load(CuQ + seq + 1) - q_start
    if tile * BLOCK_M >= q_len:
        return
    kv_len = tl.load(ContextLens + seq)
    prefix = kv_len - q_len
    kv_head = head // (num_heads // num_kv_heads)
    rows = tile * BLOCK_M + tl.arange(0, BLOCK_M)
    dims = tl.arange(0, head_dim)
    q = tl.load(
        Q + (q_start + rows[:, None]) * num_heads * head_dim + head * head_dim + dims[None, :],
        mask=rows[:, None] < q_len,
        other=0.0,
    )
    m = tl.full([BLOCK_M], -1e10, tl.float32)
    denominator = tl.zeros([BLOCK_M], tl.float32)
    acc = tl.zeros([BLOCK_M, head_dim], tl.float32)
    # Later query tiles must see the entire prefix. Stop after this tile's
    # final causal position instead of scanning future chunks/cache slots.
    end = tl.minimum(kv_len, prefix + (tile + 1) * BLOCK_M)
    for tile_n in range(tl.cdiv(end, BLOCK_N)):
        cols = tile_n * BLOCK_N + tl.arange(0, BLOCK_N)
        logical = cols // block_size
        in_range = (cols < kv_len) & (logical < table_width)
        physical = tl.load(BlockTables + seq * table_width + logical, mask=in_range, other=-1)
        valid = in_range & (physical >= 0)
        physical = tl.where(valid, physical, 0).to(tl.int64)
        base = (physical * block_size + cols % block_size) * num_kv_heads * head_dim
        offsets = base[None, :] + kv_head * head_dim + dims[:, None]
        k = tl.load(KCache + offsets, mask=valid[None, :], other=0.0)
        score = tl.dot(q, k, input_precision="ieee") * scale
        causal = (prefix + rows[:, None]) >= cols[None, :]
        score = tl.where(causal & valid[None, :], score, -1e10)
        new_m = tl.maximum(m, tl.max(score, 1))
        alpha = tl.exp(m - new_m)
        weights = tl.exp(score - new_m[:, None])
        weights = tl.where(causal & valid[None, :], weights, 0.0)
        v = tl.load(VCache + tl.trans(offsets), mask=valid[:, None], other=0.0)
        acc = acc * alpha[:, None] + tl.dot(weights.to(v.dtype), v, input_precision="ieee")
        denominator = denominator * alpha + tl.sum(weights, 1)
        m = new_m
    result = acc / tl.maximum(denominator[:, None], 1e-20)
    if SCALE_OUTPUT:
        inverse = tl.load(OutputScale + head * head_dim + dims).to(tl.float32)
        result = result.to(Output.dtype.element_ty).to(tl.float32) * inverse[None, :]
    tl.store(
        Output + (q_start + rows[:, None]) * num_heads * head_dim + head * head_dim + dims[None, :],
        result,
        mask=rows[:, None] < q_len,
    )


def paged_attention_prefill(
    q,
    k_cache,
    v_cache,
    cu_seqlens_q,
    context_lens,
    block_tables,
    scale,
    num_heads,
    num_kv_heads,
    head_dim,
    block_size,
    max_query_len,
    output_scales=None,
):
    """Variable-length chunk/mixed attention; caches must include current K/V."""
    q = q.contiguous()
    output = torch.empty_like(q)
    tile = 32 if head_dim <= 128 else 16
    grid = (triton.cdiv(max_query_len, tile), num_heads, cu_seqlens_q.numel() - 1)
    paged_attention_prefill_kernel[grid](
        q,
        k_cache,
        v_cache,
        output,
        cu_seqlens_q,
        context_lens,
        block_tables,
        scale,
        num_heads,
        num_kv_heads,
        head_dim,
        block_size,
        block_tables.shape[1],
        tile,
        tile,
        OutputScale=output_scales,
        SCALE_OUTPUT=output_scales is not None,
    )
    return output


class Attention(nn.Module):
    def __init__(
        self,
        num_heads: int,
        head_dim: int,
        scale: float = 1.0,
        num_kv_heads: int = None,
        block_size: int = 16,
    ):
        super().__init__()
        self.num_heads = num_heads
        self.head_dim = head_dim
        self.scale = scale
        self.num_kv_heads = num_kv_heads if num_kv_heads is not None else num_heads
        self.block_size = block_size
        self.k_cache = self.v_cache = torch.tensor([])
        self.kivi_cache = None
        # VL AWQ aliases O's inverse here. Keep the original FP16 store
        # boundary before multiplying, including when a graph lane is empty.
        self.register_buffer("output_scales", None, persistent=False)

    def forward(self, q: torch.Tensor, k: torch.Tensor, v: torch.Tensor) -> torch.Tensor:
        """Write current KV, then choose dense prefill, paged chunks, or decode.

        Chunked/mixed prefill reads cached history using absolute causal positions.
        Full legacy prefill and cache-free warmup retain the dense kernel.
        """
        context = get_context()
        k_cache, v_cache = self.k_cache, self.v_cache
        if self.kivi_cache is not None:
            cache = self.kivi_cache
            cache.output_scales = self.output_scales
            k = k.reshape(-1, self.num_kv_heads, self.head_dim).contiguous()
            v = v.reshape(-1, self.num_kv_heads, self.head_dim).contiguous()
            scale = self.scale / (self.head_dim**0.5)
            if not cache.owner.direct and context.slot_mapping is not None:
                cache.store(k, v, context.slot_mapping)
            if not context.is_prefill or context.block_tables is not None:
                result = cache.attention(
                    q,
                    context,
                    scale,
                    self.num_heads,
                    k if cache.owner.direct else None,
                    v if cache.owner.direct else None,
                )
            else:
                result = flash_attention_prefill(
                    q,
                    k,
                    v,
                    context.cu_seqlens_q,
                    scale,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    max_seq_len=context.max_seqlen_q,
                    output_scales=self.output_scales,
                )
            if cache.owner.direct:
                cache.commit(k, v, context)
            return result.reshape(result.shape[0], self.num_heads * self.head_dim)

        # numel()==0 表示 cache 尚未分配。warmup_model 跑在 allocate_kv_cache 之前，
        # 那一次 forward 正是这种情况：既不写也不读 cache，纯为测显存峰值。
        if k_cache.numel() > 0 and v_cache.numel() > 0 and context.slot_mapping is not None:
            # store_kvcache 要的是 (num_tokens, num_kv_heads, head_dim)
            if k.dim() == 4:
                # 批次输入 (B, N, kv_heads, dim)，摊平成 token 维。
                # 本引擎的 ModelRunner 永远走 varlen 扁平路径（k 是 3 维），
                # 这个分支是给 (B, N, hidden) 那套调用约定留的兼容。
                B, N, num_kv_heads, head_dim = k.shape
                k_to_store = k.reshape(B * N, num_kv_heads, head_dim).contiguous()
                v_to_store = v.reshape(B * N, num_kv_heads, head_dim).contiguous()
            else:
                # 已经是 (num_tokens, num_kv_heads, head_dim)
                k_to_store = k.contiguous()
                v_to_store = v.contiguous()

            store_kvcache(
                k_to_store, v_to_store, k_cache, v_cache, context.slot_mapping, self.block_size
            )

        scale = self.scale / (self.head_dim**0.5)  # self.scale 默认 1.0，即 1/sqrt(d)

        if context.is_prefill:
            if context.block_tables is not None:
                o = paged_attention_prefill(
                    q,
                    k_cache,
                    v_cache,
                    context.cu_seqlens_q,
                    context.context_lens,
                    context.block_tables,
                    scale,
                    self.num_heads,
                    self.num_kv_heads,
                    self.head_dim,
                    self.block_size,
                    context.max_seqlen_q,
                    output_scales=self.output_scales,
                )
                return o.reshape(o.shape[0], self.num_heads * self.head_dim)
            # varlen 路径：Q/K/V 全在手里，缺的只是每条序列的边界
            cu_seqlens = context.cu_seqlens_q
            if cu_seqlens is None:
                raise ValueError("cu_seqlens_q must be provided for varlen attention")

            o = flash_attention_prefill(
                q,
                k,
                v,
                cu_seqlens,
                scale,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                max_seq_len=context.max_seqlen_q,  # 只用来决定 grid 开多大
                output_scales=self.output_scales,
            )
            # (total_tokens, num_heads, head_dim) → (total_tokens, num_heads * head_dim)
            return o.reshape(o.shape[0], self.num_heads * self.head_dim)
        else:
            o = paged_attention_decode(
                q,
                k_cache,
                v_cache,
                context.block_tables,  # 逻辑块号 → 物理块号
                context.context_lens,  # 每条序列各自要看多长的历史
                scale,
                self.num_heads,
                self.num_kv_heads,
                self.head_dim,
                self.block_size,
                output_scales=self.output_scales,
            )
            # (batch_size, num_heads, head_dim) → (batch_size, num_heads * head_dim)
            return o.reshape(o.shape[0], self.num_heads * self.head_dim)
