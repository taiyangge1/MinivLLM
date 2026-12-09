"""Fused packed cache reads in paged decode and causal chunk attention."""

import torch
import triton
import triton.language as tl

from myvllm.layers.kivi import kivi_load


@triton.jit
def _load_context(
    Packed,
    Scale,
    Lower,
    Float,
    PageMap,
    physical,
    token,
    head,
    dim,
    valid,
    Raw,
    Rows,
    DIRECT: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    KEY: tl.constexpr,
    start,
    prefix,
    raw_base,
    logical_token,
    N: tl.constexpr,
    SPECIALIZE: tl.constexpr,
):
    """Uniform tiles avoid constructing all three KV source paths per element.

    Only fully current tiles bypass Rows; boundary tiles keep the generic reader
    so partial pages and retiring-slot aliases retain exactly the old semantics.
    """
    if DIRECT and SPECIALIZE:
        if start >= prefix:
            row = raw_base + logical_token - prefix
            offset = (row.to(tl.int64) * H + head) * D + dim
            result = tl.load(Raw + offset, mask=valid, other=0.0)
        else:
            slots = tl.load(PageMap + physical, mask=valid, other=-1)
            packed_only = (start + N <= prefix) & (tl.max(tl.reshape(slots, (N,)), 0) < 0)
            if packed_only:
                result = kivi_load(
                    Packed,
                    Scale,
                    Lower,
                    Float,
                    PageMap,
                    physical,
                    token,
                    head,
                    dim,
                    valid,
                    Raw,
                    Rows,
                    False,
                    B,
                    H,
                    D,
                    G,
                    BITS,
                    KEY,
                    True,
                )
            else:
                result = kivi_load(
                    Packed,
                    Scale,
                    Lower,
                    Float,
                    PageMap,
                    physical,
                    token,
                    head,
                    dim,
                    valid,
                    Raw,
                    Rows,
                    True,
                    B,
                    H,
                    D,
                    G,
                    BITS,
                    KEY,
                )
    else:
        result = kivi_load(
            Packed,
            Scale,
            Lower,
            Float,
            PageMap,
            physical,
            token,
            head,
            dim,
            valid,
            Raw,
            Rows,
            DIRECT,
            B,
            H,
            D,
            G,
            BITS,
            KEY,
        )
    return result


@triton.jit
def _decode(
    output_ptr,
    query_ptr,
    k_cache_ptr,
    v_cache_ptr,
    block_tables_ptr,
    context_lens_ptr,
    KS,
    KL,
    VS,
    VL,
    FK,
    FV,
    PageMap,
    RawK,
    RawV,
    Rows,
    DIRECT: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    scale: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    max_num_blocks: tl.constexpr,
    BLOCK_N: tl.constexpr,
    Partial=None,
    SPLIT_SIZE: tl.constexpr = 0,
    NUM_SPLITS: tl.constexpr = 1,
    SPECIALIZE: tl.constexpr = True,
    OutputScale=None,
    SCALE_OUTPUT: tl.constexpr = False,
):
    """decode 的 attention：从分页 cache 现查现读历史，一次算 1 个 token 的 1 个 q 头。

    Grid: (batch_size, num_heads, splits)。每条序列只贡献一行 query；第三维
    可把历史 KV 切成独立范围。SPLIT_SIZE=0 时每头使用一个 program。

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
    if SPLIT_SIZE:
        # Captured graphs use the capacity upper bound even for short requests.
        # Only split zero executes short contexts; reduction bypasses them too.
        if context_len <= SPLIT_SIZE and tl.program_id(2) != 0:
            return

    # Q: (batch_size, num_heads, head_dim)，本 program 只取一行
    offs_d = tl.arange(0, head_dim)
    q_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
    q = tl.load(query_ptr + q_offset)

    # 与 prefill 相同的 online softmax 三件套，只是每套都退化成一维
    acc = tl.zeros([head_dim], dtype=tl.float32)
    l_i = 0.0
    m_i = -1e10

    max_chunks = tl.cdiv(context_len, BLOCK_N)

    first_chunk = 0
    if SPLIT_SIZE:
        first_chunk = tl.program_id(2) * (SPLIT_SIZE // BLOCK_N)
        max_chunks = tl.minimum(max_chunks, first_chunk + SPLIT_SIZE // BLOCK_N)
    for chunk_idx in range(first_chunk, max_chunks):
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

            k = _load_context(
                k_cache_ptr,
                KS,
                KL,
                FK,
                PageMap,
                physical_block[None, :],
                offs_in_block[None, :],
                kv_head_idx,
                offs_d[:, None],
                valid[None, :],
                RawK,
                Rows,
                DIRECT,
                block_size,
                num_kv_heads,
                head_dim,
                G,
                BITS,
                True,
                token_start,
                context_len - 1,
                batch_idx,
                offs_n[None, :],
                BLOCK_N,
                SPECIALIZE,
            )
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

            v = _load_context(
                v_cache_ptr,
                VS,
                VL,
                FV,
                PageMap,
                physical_block[None, :],
                offs_in_block[None, :],
                kv_head_idx,
                offs_d[:, None],
                valid[None, :],
                RawV,
                Rows,
                DIRECT,
                block_size,
                num_kv_heads,
                head_dim,
                G,
                BITS,
                False,
                token_start,
                context_len - 1,
                batch_idx,
                offs_n[None, :],
                BLOCK_N,
                SPECIALIZE,
            )
            v = tl.cast(v, tl.float32)
            weight = tl.where(valid, p, 0.0)
            acc = acc + tl.sum(weight[None, :] * v, axis=1)
            l_i = l_i + tl.sum(weight)

            m_i = m_i_new

    # 这里必须兜底 eps：CUDA graph 的 padding 车道 context_len = 0，上面的循环一次
    # 都不会进，l_i 保持 0，直接相除会得到 NaN。max(l_i, 1e-20) 让这些车道输出全 0。
    if SPLIT_SIZE:
        if context_len <= SPLIT_SIZE:
            output_offset = (batch_idx * num_heads + head_idx) * head_dim + offs_d
            output = acc / tl.maximum(l_i, 1e-20)
            if SCALE_OUTPUT:
                inverse = tl.load(OutputScale + head_idx * head_dim + offs_d).to(tl.float32)
                output = output.to(output_ptr.dtype.element_ty).to(tl.float32) * inverse
            tl.store(output_ptr + output_offset, output)
        else:
            base = ((batch_idx * num_heads + head_idx) * NUM_SPLITS + tl.program_id(2)) * (
                head_dim + 2
            )
            tl.store(Partial + base + offs_d, acc, mask=first_chunk < max_chunks)
            tl.store(Partial + base + head_dim, m_i)
            tl.store(Partial + base + head_dim + 1, l_i)
    else:
        output = acc / tl.maximum(l_i, 1e-20)
        output_offset = batch_idx * num_heads * head_dim + head_idx * head_dim + offs_d
        if SCALE_OUTPUT:
            inverse = tl.load(OutputScale + head_idx * head_dim + offs_d).to(tl.float32)
            output = output.to(output_ptr.dtype.element_ty).to(tl.float32) * inverse
        tl.store(output_ptr + output_offset, output)


@triton.jit
def _decode_reduce(
    Output,
    Partial,
    D: tl.constexpr,
    SPLITS: tl.constexpr,
    TILE: tl.constexpr,
    ContextLens,
    HEADS: tl.constexpr,
    SPLIT_SIZE: tl.constexpr,
    OutputScale=None,
    SCALE_OUTPUT: tl.constexpr = False,
):
    """Merge online-softmax states; mask empty ranges and bypass short rows."""
    row = tl.program_id(0)
    if tl.load(ContextLens + row // HEADS) <= SPLIT_SIZE:
        return
    splits = tl.arange(0, TILE)
    dims = tl.arange(0, D)
    base = (row * SPLITS + splits) * (D + 2)
    m = tl.load(Partial + base + D, mask=splits < SPLITS, other=-1e10)
    normalizer = tl.load(Partial + base + D + 1, mask=splits < SPLITS, other=0.0)
    factor = tl.exp(m - tl.max(m, 0))
    values = tl.load(
        Partial + base[:, None] + dims[None, :],
        mask=(splits[:, None] < SPLITS) & (normalizer[:, None] > 0),
        other=0.0,
    )
    result = tl.sum(values * factor[:, None], 0) / tl.maximum(tl.sum(normalizer * factor, 0), 1e-20)
    # Scale after merging partial FP32 states and rounding the final result;
    # scaling each partial would introduce a different FP16 rounding path.
    if SCALE_OUTPUT:
        inverse = tl.load(OutputScale + (row % HEADS) * D + dims).to(tl.float32)
        result = result.to(Output.dtype.element_ty).to(tl.float32) * inverse
    tl.store(Output + row * D + dims, result)


@triton.jit
def _prefill(
    Q,
    KCache,
    VCache,
    Output,
    CuQ,
    ContextLens,
    BlockTables,
    KS,
    KL,
    VS,
    VL,
    FK,
    FV,
    PageMap,
    RawK,
    RawV,
    Rows,
    DIRECT: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
    scale: tl.constexpr,
    num_heads: tl.constexpr,
    num_kv_heads: tl.constexpr,
    head_dim: tl.constexpr,
    block_size: tl.constexpr,
    table_width: tl.constexpr,
    BLOCK_M: tl.constexpr,
    BLOCK_N: tl.constexpr,
    SPECIALIZE: tl.constexpr = True,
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
        k = _load_context(
            KCache,
            KS,
            KL,
            FK,
            PageMap,
            physical[None, :],
            cols[None, :] % block_size,
            kv_head,
            dims[:, None],
            valid[None, :],
            RawK,
            Rows,
            DIRECT,
            block_size,
            num_kv_heads,
            head_dim,
            G,
            BITS,
            True,
            tile_n * BLOCK_N,
            prefix,
            q_start,
            cols[None, :],
            BLOCK_N,
            SPECIALIZE,
        )
        score = tl.dot(q, k, input_precision="ieee") * scale
        causal = (prefix + rows[:, None]) >= cols[None, :]
        score = tl.where(causal & valid[None, :], score, -1e10)
        new_m = tl.maximum(m, tl.max(score, 1))
        alpha = tl.exp(m - new_m)
        weights = tl.exp(score - new_m[:, None])
        weights = tl.where(causal & valid[None, :], weights, 0.0)
        v = _load_context(
            VCache,
            VS,
            VL,
            FV,
            PageMap,
            physical[:, None],
            cols[:, None] % block_size,
            kv_head,
            dims[None, :],
            valid[:, None],
            RawV,
            Rows,
            DIRECT,
            block_size,
            num_kv_heads,
            head_dim,
            G,
            BITS,
            False,
            tile_n * BLOCK_N,
            prefix,
            q_start,
            cols[:, None],
            BLOCK_N,
            SPECIALIZE,
        )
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


def attend(q, cache, context, scale, heads, k=None, v=None):
    owner = cache.owner
    q = q.contiguous()
    out = torch.empty_like(q)
    output_scales = getattr(cache, "output_scales", None)
    params = (
        cache.k_scale,
        cache.k_lower,
        cache.v_scale,
        cache.v_lower,
        cache.k_float,
        cache.v_float,
        owner.page_map,
        k.contiguous() if k is not None else cache.k_float,
        v.contiguous() if v is not None else cache.v_float,
        owner.row_map if owner.direct else owner.page_map,
        owner.direct and k is not None,
        owner.group_size,
        owner.bits,
    )
    if context.is_prefill:
        tile = 32 if owner.dim <= 128 else 16
        columns, stages = tile, 3
        if owner.direct and q.dtype == torch.float16 and owner.dim <= 128:
            tile = 64 if context.max_seqlen_q >= 64 else 32
            columns, stages = tile, 1
        _prefill[
            (triton.cdiv(context.max_seqlen_q, tile), heads, context.cu_seqlens_q.numel() - 1)
        ](
            q,
            cache.k_packed,
            cache.v_packed,
            out,
            context.cu_seqlens_q,
            context.context_lens,
            context.block_tables,
            *params,
            scale,
            heads,
            owner.heads,
            owner.dim,
            owner.block_size,
            context.block_tables.shape[1],
            tile,
            columns,
            OutputScale=output_scales,
            SCALE_OUTPUT=output_scales is not None,
            enable_fp_fusion=owner.direct,
            num_stages=stages,
        )
    else:
        capacity = context.block_tables.shape[1] * owner.block_size
        split_size = max(256, triton.cdiv(capacity, 16 * 64) * 64)
        split = owner.direct and owner.split_decode and capacity >= 512 and q.shape[0] <= 4
        splits = triton.cdiv(capacity, split_size) if split else 1
        partial = (
            torch.empty(
                (q.shape[0], heads, splits, owner.dim + 2), device=q.device, dtype=torch.float32
            )
            if split
            else None
        )
        _decode[(q.shape[0], heads, splits)](
            out,
            q,
            cache.k_packed,
            cache.v_packed,
            context.block_tables,
            context.context_lens,
            *params,
            scale,
            heads,
            owner.heads,
            owner.dim,
            owner.block_size,
            context.block_tables.shape[1],
            64 if owner.dim <= 128 else 32,
            Partial=partial,
            SPLIT_SIZE=split_size if split else 0,
            NUM_SPLITS=splits,
            SPECIALIZE=owner.split_decode and capacity >= 512,
            OutputScale=output_scales,
            SCALE_OUTPUT=output_scales is not None,
            enable_fp_fusion=owner.direct,
        )
        if split:
            _decode_reduce[(q.shape[0] * heads,)](
                out,
                partial,
                owner.dim,
                splits,
                triton.next_power_of_2(splits),
                context.context_lens,
                heads,
                split_size,
                OutputScale=output_scales,
                SCALE_OUTPUT=output_scales is not None,
                num_warps=4,
            )
    return out
