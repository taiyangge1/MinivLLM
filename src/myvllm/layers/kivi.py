"""Packed paged KIVI-style cache with bounded FP staging and fused GPU reads.

Page-aligned residual eviction is deliberate: unlike the paper's value queue,
K and V transition together when a complete page leaves the residual region.
"""

import torch
import triton
import triton.language as tl

from myvllm.engine.kivi_pages import DirectKiviPagePlanner, KiviPagePlanner


@triton.jit
def kivi_load(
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
    PACKED_ONLY: tl.constexpr = False,
):
    if DIRECT and not PACKED_ONLY:
        row = tl.load(Rows + physical * B + token)
        current = row >= 0
        raw_offset = (tl.maximum(row, 0).to(tl.int64) * H + head) * D + dim
        raw = tl.load(Raw + raw_offset, mask=valid & current, other=0.0)
        valid = valid & ~current
    if PACKED_ONLY:
        packed_valid = valid
    else:
        slot = tl.load(PageMap + physical)
        staged = slot >= 0
        safe_slot = tl.maximum(slot, 0).to(tl.int64)
        float_offset = ((safe_slot * B + token) * H + head) * D + dim
        original = tl.load(Float + float_offset, mask=valid & staged, other=0.0)
        packed_valid = valid & ~staged
    packed_offset = ((physical * B + token) * H + head) * (D // (8 // BITS))
    packed_offset += dim // (8 // BITS)
    byte = tl.load(Packed + packed_offset, mask=packed_valid, other=0).to(tl.int32)
    code = (byte >> ((dim % (8 // BITS)) * BITS)) & ((1 << BITS) - 1)
    if KEY:
        meta = ((physical * (B // G) + token // G) * H + head) * D + dim
    else:
        meta = ((physical * B + token) * H + head) * (D // G) + dim // G
    scale = tl.load(Scale + meta, mask=packed_valid, other=0.0)
    lower = tl.load(Lower + meta, mask=packed_valid, other=0.0)
    # Match explicit reconstruction rounding in the independent reference.
    rebuilt = tl.extra.cuda.libdevice.add_rn(
        tl.extra.cuda.libdevice.mul_rn(code.to(tl.float32), scale.to(tl.float32)),
        lower.to(tl.float32),
    ).to(Float.dtype.element_ty)
    if PACKED_ONLY:
        return rebuilt
    else:
        result = tl.where(staged, original, rebuilt)
        if DIRECT:
            result = tl.where(current, raw, result)
        return result


@triton.jit
def _store(K, V, FK, FV, Map, Slots, B: tl.constexpr, H: tl.constexpr, D: tl.constexpr):
    row, head = tl.program_id(0), tl.program_id(1)
    slot = tl.load(Slots + row)
    if slot >= 0:
        page = slot // B
        staging = tl.load(Map + page)
        if staging < 0:
            return
        dims = tl.arange(0, D)
        source = (row * H + head) * D + dims
        target = ((staging.to(tl.int64) * B + slot % B) * H + head) * D + dims
        tl.store(FK + target, tl.load(K + source))
        tl.store(FV + target, tl.load(V + source))


@triton.jit
def _compress(
    FK,
    FV,
    PK,
    PV,
    KS,
    KL,
    VS,
    VL,
    Map,
    Pages,
    RawK,
    RawV,
    Rows,
    DIRECT: tl.constexpr,
    STAGING: tl.constexpr,
    PAGES: tl.constexpr,
    B: tl.constexpr,
    H: tl.constexpr,
    D: tl.constexpr,
    G: tl.constexpr,
    BITS: tl.constexpr,
):
    page = tl.load(Pages + tl.program_id(0)).to(tl.int64)
    if page < 0:
        return
    layer_head = tl.program_id(1)
    layer, head = layer_head // H, layer_head % H
    slot = tl.load(Map + page).to(tl.int64)
    t = tl.arange(0, B)
    d = tl.arange(0, D)
    offset = (((layer * STAGING + slot) * B + t[:, None]) * H + head) * D + d[None, :]
    if DIRECT:
        row = tl.load(Rows + page * B + t)
        current = row >= 0
        raw_offset = (tl.maximum(row, 0).to(tl.int64)[:, None] * H + head) * D + d[None, :]
        k_raw = tl.load(RawK + raw_offset, mask=current[:, None], other=0.0).to(tl.float32)
        v_raw = tl.load(RawV + raw_offset, mask=current[:, None], other=0.0).to(tl.float32)
        old_valid = (slot >= 0) & ~current[:, None]
        safe_offset = (
            ((layer * STAGING + tl.maximum(slot, 0)) * B + t[:, None]) * H + head
        ) * D + d[None, :]
        k_old = tl.load(FK + safe_offset, mask=old_valid, other=0.0).to(tl.float32)
        v_old = tl.load(FV + safe_offset, mask=old_valid, other=0.0).to(tl.float32)
        k = tl.where(current[:, None], k_raw, k_old)
        v = tl.where(current[:, None], v_raw, v_old)
    else:
        k = tl.load(FK + offset).to(tl.float32)
        v = tl.load(FV + offset).to(tl.float32)
    kg = tl.reshape(k, (B // G, G, D))
    vg = tl.reshape(v, (B, D // G, G))
    kl, ku = tl.min(kg, 1), tl.max(kg, 1)
    vl, vu = tl.min(vg, 2), tl.max(vg, 2)
    ks = tl.where(ku == kl, 1.0, (ku - kl) / ((1 << BITS) - 1))
    vs = tl.where(vu == vl, 1.0, (vu - vl) / ((1 << BITS) - 1))
    if KS.dtype.element_ty == tl.float16:
        kl = tl.minimum(tl.maximum(kl, -65504.0), 65504.0).to(tl.float16).to(tl.float32)
        vl = tl.minimum(tl.maximum(vl, -65504.0), 65504.0).to(tl.float16).to(tl.float32)
        ks = tl.minimum(tl.maximum(ks, 2.0**-24), 65504.0).to(tl.float16).to(tl.float32)
        vs = tl.minimum(tl.maximum(vs, 2.0**-24), 65504.0).to(tl.float16).to(tl.float32)
    else:
        ks = tl.maximum(ks, 2.0**-126)
        vs = tl.maximum(vs, 2.0**-126)
    # IEEE division + ties-to-even; do not use reciprocal approximation.
    kc = tl.div_rn(kg - kl[:, None, :], ks[:, None, :])
    vc = tl.div_rn(vg - vl[:, :, None], vs[:, :, None])
    kc = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.nearbyint(kc), 0), (1 << BITS) - 1)
    vc = tl.minimum(tl.maximum(tl.extra.cuda.libdevice.nearbyint(vc), 0), (1 << BITS) - 1)
    kc, vc = tl.reshape(kc, (B, D)).to(tl.int32), tl.reshape(vc, (B, D)).to(tl.int32)
    lanes: tl.constexpr = 8 // BITS
    shifts = tl.arange(0, lanes) * BITS
    kp = tl.sum(tl.reshape(kc, (B, D // lanes, lanes)) << shifts[None, None, :], 2)
    vp = tl.sum(tl.reshape(vc, (B, D // lanes, lanes)) << shifts[None, None, :], 2)
    pd = tl.arange(0, D // lanes)
    out = (((layer * PAGES + page) * B + t[:, None]) * H + head) * (D // lanes) + pd[None, :]
    tl.store(PK + out, kp.to(tl.uint8))
    tl.store(PV + out, vp.to(tl.uint8))
    kt = tl.arange(0, B // G)
    ko = (((layer * PAGES + page) * (B // G) + kt[:, None]) * H + head) * D + d[None, :]
    vd = tl.arange(0, D // G)
    vo = (((layer * PAGES + page) * B + t[:, None]) * H + head) * (D // G) + vd[None, :]
    tl.store(KS + ko, ks)
    tl.store(KL + ko, kl)
    tl.store(VS + vo, vs)
    tl.store(VL + vo, vl)


@triton.jit
def _mark_rows(Slots, Rows, N: tl.constexpr, TILE: tl.constexpr):
    row = tl.program_id(0) * TILE + tl.arange(0, TILE)
    slot = tl.load(Slots + row, mask=row < N, other=-1)
    tl.store(Rows + tl.maximum(slot, 0), row.to(tl.int32), mask=(row < N) & (slot >= 0))


def cache_layout(config, dtype):
    b, d = config["block_size"], config["head_dim"]
    h, layers = config["num_kv_heads"] // config["world_size"], config["num_layers"]
    g, bits = config["kv_cache_group_size"], config["kv_cache_bits"]
    direct = config.get("kv_cache_direct_write", True)
    # Direct writes only reserve recent tails; current chunks remain raw inputs.
    staging = config["max_num_sequences"] * (config["kv_cache_residual_tokens"] // b + 1)
    if not direct:
        staging += config["max_num_sequences"] + (config["max_num_batched_tokens"] + b - 1) // b
    fixed = 2 * layers * staging * b * h * d * dtype.itemsize
    meta_bytes = 2 if config.get("kv_cache_metadata_dtype", "float16") == "float16" else 4
    per_page = (
        layers
        * (2 * b * h * d * bits // 8 + 2 * meta_bytes * ((b // g) * h * d + b * h * (d // g)))
        + 4
    )
    if direct:
        fixed += 4 * (
            staging + (config["max_num_batched_tokens"] + b - 1) // b + config["max_num_sequences"]
        )
        per_page += 4 + 4 * b
    return staging, fixed, per_page


class LayerKiviCache:
    def __init__(self, owner, layer):
        self.owner = owner
        self.k_packed, self.v_packed = owner.packed[0, layer], owner.packed[1, layer]
        self.k_scale, self.k_lower = owner.k_meta[0, layer], owner.k_meta[1, layer]
        self.v_scale, self.v_lower = owner.v_meta[0, layer], owner.v_meta[1, layer]
        self.k_float, self.v_float = owner.floating[0, layer], owner.floating[1, layer]

    def store(self, k, v, slots, *, post=False):
        _store[(k.shape[0], self.owner.heads)](
            k.contiguous(),
            v.contiguous(),
            self.k_float,
            self.v_float,
            self.owner.post_map if post else self.owner.page_map,
            slots,
            self.owner.block_size,
            self.owner.heads,
            self.owner.dim,
        )

    def attention(self, q, context, scale, heads, k=None, v=None):
        from myvllm.layers.kivi_attention import attend

        return attend(q, self, context, scale, heads, k, v)

    def commit(self, k, v, context):
        owner = self.owner
        if not owner.direct:
            return
        k, v = k.contiguous(), v.contiguous()
        # Decode uses a fixed bound, so CUDA Graph includes compression even
        # when its capture inputs contain only -1 padding candidates.
        count = owner.compression_count if context.is_prefill else k.shape[0]
        if count:
            _compress[(count, owner.heads)](
                self.k_float,
                self.v_float,
                self.k_packed,
                self.v_packed,
                self.k_scale,
                self.k_lower,
                self.v_scale,
                self.v_lower,
                owner.page_map,
                owner.compression_pages,
                k,
                v,
                owner.row_map,
                True,
                owner.staging_pages,
                owner.pages,
                owner.block_size,
                owner.heads,
                owner.dim,
                owner.group_size,
                owner.bits,
                enable_fp_fusion=False,
            )
        self.store(k, v, context.slot_mapping, post=True)


class KiviCache:
    def __init__(self, config, dtype, device, pages):
        self.block_size, self.dim = config["block_size"], config["head_dim"]
        self.heads = config["num_kv_heads"] // config["world_size"]
        self.layers, self.pages = config["num_layers"], pages
        self.direct = config.get("kv_cache_direct_write", True)
        self.split_decode = True
        self.metadata_dtype = getattr(torch, config.get("kv_cache_metadata_dtype", "float16"))
        self.group_size, self.bits = config["kv_cache_group_size"], config["kv_cache_bits"]
        self.staging_pages, _, _ = cache_layout(config, dtype)
        b, h, d, g = self.block_size, self.heads, self.dim, self.group_size
        self.floating = torch.empty(
            2, self.layers, self.staging_pages, b, h, d, dtype=dtype, device=device
        )
        self.packed = torch.empty(
            2, self.layers, pages, b, h, d * self.bits // 8, dtype=torch.uint8, device=device
        )
        self.k_meta = torch.empty(
            2, self.layers, pages, b // g, h, d, dtype=self.metadata_dtype, device=device
        )
        self.v_meta = torch.empty(
            2, self.layers, pages, b, h, d // g, dtype=self.metadata_dtype, device=device
        )
        self.page_map = torch.full((pages,), -1, dtype=torch.int32, device=device)
        self.post_map = torch.full_like(self.page_map, -1) if self.direct else None
        self.row_map = (
            torch.full((pages * b,), -1, dtype=torch.int32, device=device) if self.direct else None
        )
        limit = (
            self.staging_pages
            + (config["max_num_batched_tokens"] + b - 1) // b
            + config["max_num_sequences"]
        )
        self.compression_pages = (
            torch.full((limit,), -1, dtype=torch.int32, device=device) if self.direct else None
        )
        self.compression_count = 0
        self.pending_pages = []
        planner = DirectKiviPagePlanner if self.direct else KiviPagePlanner
        self.planner = planner(pages, self.staging_pages, b)
        self.compressed_pages = 0
        self.quantized = set()

    @property
    def nbytes(self):
        return sum(t.numel() * t.element_size() for t in self.tensors)

    @property
    def tensors(self):
        return tuple(
            t
            for t in (
                self.floating,
                self.packed,
                self.k_meta,
                self.v_meta,
                self.page_map,
                self.post_map,
                self.row_map,
                self.compression_pages,
            )
            if t is not None
        )

    @property
    def auxiliary_bytes(self):
        return sum(t.numel() * t.element_size() for t in self.tensors[4:])

    def _upload_map(self, values=None, target=None):
        host = torch.tensor(
            self.planner.mapping if values is None else values, dtype=torch.int32, pin_memory=True
        )
        (self.page_map if target is None else target).copy_(host, non_blocking=True)

    def prepare(self, writes, live, protected=None, slots=None):
        for page, begin, _ in writes:
            if begin == 0:
                self.quantized.discard(page)
        if self.direct:
            if protected is None or slots is None:
                raise ValueError("Direct KIVI requires protected pages and current slots")
            old, post, pages = self.planner.plan(writes, live, protected)
            self._upload_map(old)
            self._upload_map(post, self.post_map)
            self.row_map.fill_(-1)
            _mark_rows[(triton.cdiv(slots.numel(), 256),)](slots, self.row_map, slots.numel(), 256)
            self.compression_pages.fill_(-1)
            if pages:
                host = torch.tensor(pages, dtype=torch.int32, pin_memory=True)
                self.compression_pages[: len(pages)].copy_(host, non_blocking=True)
            self.compression_count = len(pages)
            self.pending_pages = pages
        else:
            self.planner.prepare(writes, live)
            self._upload_map()

    def finish(self, protected):
        if self.direct:
            self.planner.commit()
            self.quantized.update(self.pending_pages)
            self.compressed_pages += len(self.pending_pages)
            self.page_map.copy_(self.post_map)
            return
        pages = self.planner.compression_candidates(protected)
        if pages:
            selected = torch.tensor(pages, device=self.page_map.device, dtype=torch.int32)
            _compress[(len(pages), self.layers * self.heads)](
                self.floating[0],
                self.floating[1],
                self.packed[0],
                self.packed[1],
                self.k_meta[0],
                self.k_meta[1],
                self.v_meta[0],
                self.v_meta[1],
                self.page_map,
                selected,
                self.floating[0],
                self.floating[1],
                self.page_map,
                False,
                self.staging_pages,
                self.pages,
                self.block_size,
                self.heads,
                self.dim,
                self.group_size,
                self.bits,
                enable_fp_fusion=False,
            )
            self.planner.commit_compression(pages)
            self.quantized.update(pages)
            self.compressed_pages += len(pages)
            self._upload_map()
