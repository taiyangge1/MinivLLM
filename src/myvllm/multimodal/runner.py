"""Single-request runner reusing the production paged attention and sampling."""

import json
import math
from pathlib import Path
from time import perf_counter

import torch

from myvllm.engine.model_runner import ModelRunner
from myvllm.multimodal.cache import VisionFeatureCache, feature_key
from myvllm.multimodal.inputs import image_positions
from myvllm.multimodal.model import Qwen3VLDecoder, load_multimodal_weights
from myvllm.utils.context import get_context, reset_context, set_context


def validate_vl_awq_calibration(checkpoint):
    """Reject text-only/stale artifacts before installing decoder weights."""
    from myvllm.layers.awq import sha256
    from myvllm.utils.experiment import ROOT

    manifest = json.loads((Path(checkpoint) / "calibration.json").read_text())
    if manifest.get("scope") != "qwen3_vl_language_decoder_real_images":
        raise ValueError("Expected VL decoder calibration with real image inputs")
    data = Path(manifest["calibration_file"])
    if not data.is_file() or sha256(data) != manifest["calibration_sha256"]:
        raise ValueError("VL calibration data identity changed")
    records = [json.loads(line) for line in data.read_text().splitlines()]
    images = [r for r in records if r.get("image")]
    if not images or len(images) != manifest.get("calibration_images"):
        raise ValueError("VL AWQ requires actual image calibration")
    for row in images:
        if sha256(ROOT / row["image"]) != row["image_sha256"]:
            raise ValueError("VL calibration image identity changed")
    return manifest


class MultimodalRunner(ModelRunner):
    def __init__(self, config, hf_config):
        self.config = config
        self.hf_config = hf_config
        self.rank, self.world_size, self.event = 0, 1, None
        self.block_size = config["block_size"]
        self.enforce_eager = config["enforce_eager"]
        self.closed, self.shm, self.kivi_cache = False, None, None
        self.model, self.kv_cache = None, None
        self.graphs, self.short_graphs, self.graph_vars = {}, {}, {}
        self.short_context_limit = 0
        self.prepared = None
        self.states = {}
        self.vision_cache = VisionFeatureCache(
            config["vision_cache_bytes"], config["vision_cache_entries"]
        )
        self.vision_namespace = json.dumps(
            dict(
                model=config["model_name_or_path"],
                config=hf_config.to_dict(),
                dtype="float16",
                vision_backend="sdpa",
                vision_patch_backend=config["vision_patch_backend"],
                min_pixels=config["min_image_pixels"],
                max_pixels=config["max_image_pixels"],
            ),
            sort_keys=True,
            default=str,
        )
        self.vision_forward_calls = 0
        self.batch_prepared = None
        self.decode_delta = 0
        self.device, self.dtype = torch.device("cuda", 0), torch.float16
        self.input_buffers, self.input_buffer_cursor = {}, 0
        self.graph_replays = 0
        self.graph_batch_counts = {}
        torch.cuda.set_device(self.device)
        torch.cuda.reset_peak_memory_stats()
        old_dtype = torch.get_default_dtype()
        hf_config.vision_config._attn_implementation = "sdpa"
        try:
            torch.set_default_dtype(self.dtype)
            self.model = (
                Qwen3VLDecoder(hf_config, block_size=self.block_size).to(self.device).eval()
            )
        finally:
            torch.set_default_dtype(old_dtype)
        self.model.install_mrope()
        self.model.visual.patch_embed.backend = config["vision_patch_backend"]
        self.loaded_parameters = load_multimodal_weights(self.model, config["model_name_or_path"])
        from myvllm.layers.sampler import SamplerLayer

        self.sampler = SamplerLayer()
        self.weight_quantization_profile = None
        load_peak = torch.cuda.max_memory_allocated()
        if config["weight_quantization"] == "awq":
            from myvllm.layers.awq import load_quantized_model

            validate_vl_awq_calibration(config["awq_checkpoint"])
            self.weight_quantization_profile = load_quantized_model(
                self.model,
                config["awq_checkpoint"],
                config["model_name_or_path"],
                config["weight_group_size"],
            )
            from myvllm.layers.linear import LinearBase

            for module in self.model.modules():
                if isinstance(module, LinearBase) and module.weight is None:
                    module._awq_vl_prefill = config["awq_prefill_optimized"]
                    module._awq_prefill_kernel = config["awq_prefill_kernel"] == "pipeline"
            self.weight_quantization_profile["prefill_kernel"] = config["awq_prefill_kernel"]
            self.weight_quantization_profile["mlp_kernel_policy"] = dict(
                active=config["awq_prefill_kernel"] == "pipeline",
                gate_up_fused_min_rows=128,
                gate_up_tile=[128, 64, 64, 2, 4],
                down_proj_fused_min_rows=64,
                down_proj_tile=[128, 32, 64, 2, 4],
                down_proj_dense_min_rows=129,
                dense_workspace_required=True,
                symmetric_group128_row_only=True,
                extra_persistent_storage_bytes=0,
            )
            self.weight_quantization_profile["vl_prefill_optimized"] = config[
                "awq_prefill_optimized"
            ]
            self.weight_quantization_profile["vl_prefill_policy"] = dict(
                o_proj_dense_min_rows=128,
                down_proj_dense_min_rows=129,
                qkv_128_tile=[128, 32, 64, 2],
                otherwise="legacy dispatch",
                symmetric_group128_only=True,
                extra_persistent_storage_bytes=0,
            )
            from myvllm.layers.w4_layout import repack_model

            self.weight_quantization_profile["runtime_layout"] = repack_model(
                self.model, config["awq_weight_layout"]
            )
            torch.cuda.empty_cache()
        # This milestone caps KV capacity explicitly instead of filling free VRAM.
        # Keep >=512 MiB outside KV for bounded image/text transient activations.
        self.memory_profile = {
            "activation_reserve_bytes": 512 * 2**20 + config["vision_cache_bytes"],
            "graph_reserve_bytes": 64 * 2**20 if not self.enforce_eager else 0,
            "checkpoint_load_peak_bytes": load_peak,
        }
        self.allocate_kv_cache()
        if config["weight_quantization"] == "awq" and config["awq_prefill_optimized"]:
            for index, block in enumerate(self.model.model.layers):
                attention = block.self_attn.attention
                projection = block.self_attn.o_proj
                attention.output_scales = projection.input_scales
                if attention.kivi_cache is not None:
                    attention.kivi_cache.output_scales = projection.input_scales
                projection.input_scale_fused = True
                self.weight_quantization_profile["scale_placement"].append(
                    dict(layer=index, producer="self_attn.attention")
                )
            self.weight_quantization_profile["attention_output_scale_fusion_layers"] = len(
                self.model.model.layers
            )
            self.weight_quantization_profile["producer_fused_projections"] = len(
                self.weight_quantization_profile["scale_placement"]
            )
            self.weight_quantization_profile["inline_scaled_projections"] = (
                self.weight_quantization_profile["quantized_layers"]
                - self.weight_quantization_profile["producer_fused_projections"]
            )
            self.weight_quantization_profile["vl_prefill_policy"]["o_proj_dense_min_rows"] = 512
        if config["max_cached_blocks"] * self.block_size < config["max_model_length"]:
            raise RuntimeError("Insufficient GPU memory for the configured full request capacity")
        if not self.enforce_eager:
            self.capture_cudagraph()
        self.memory_profile["allocated_after_init_bytes"] = torch.cuda.memory_allocated()
        from myvllm.layers.rtn import model_weight_bytes

        self.memory_profile["model_weight_bytes"] = model_weight_bytes(self.model)
        self.memory_profile["weight_quantization"] = self.weight_quantization_profile
        self.memory_profile["visual_weight_bytes"] = sum(
            p.numel() * p.element_size() for p in self.model.visual.parameters()
        )

    @torch.inference_mode()
    def prepare(self, inputs, *, geometry=None):
        ids = inputs["input_ids"]
        if ids.ndim != 2 or ids.shape[0] != 1:
            raise ValueError("Only batch1 is supported")
        if ids.numel() >= self.config["max_model_length"]:
            raise ValueError("Expanded multimodal prompt leaves no room for generation")
        c = self.hf_config
        positions, delta = (
            geometry
            if geometry is not None
            else image_positions(
                ids[0],
                inputs.get("image_grid_thw"),
                image_token_id=c.image_token_id,
                vision_start_token_id=c.vision_start_token_id,
                merge_size=c.vision_config.spatial_merge_size,
            )
        )
        ids_gpu = ids[0].to(self.device)
        embeds = self.model.model.embed_tokens(ids_gpu)
        deepstack, indices, image_embeds = None, None, None
        image_start = None
        cache_hit = False
        torch.cuda.synchronize()
        start = perf_counter()
        # Keep the caller's interval watermark: resetting per image would lose
        # an earlier mixed/prefill batch's peak before all requests complete.
        if "pixel_values" in inputs:
            grid_cpu = inputs["image_grid_thw"]
            # Grid dimensions are patch counts; enforce the same pixel bound as processor.
            if (
                int(grid_cpu[:, 1:].prod(-1).sum()) * c.vision_config.patch_size**2
                > self.config["max_image_pixels"]
            ):
                raise ValueError("Processed image exceeds the configured pixel budget")
            key = (
                feature_key(inputs, self.vision_namespace)
                if self.vision_cache.capacity_bytes
                else None
            )
            features = self.vision_cache.get(key)
            cache_hit = features is not None
            if features is None:
                pixels = inputs["pixel_values"].to(self.device, self.dtype)
                # HF SDPA uses grid scalars and split lengths on the host.
                # Keeping these integers on CPU avoids per-block D2H fences;
                # position tensors are still built on the visual weight device.
                grid = grid_cpu if self.config["optimize_inputs"] else grid_cpu.to(self.device)
                image_embeds, deepstack = self.model.visual(pixels, grid_thw=grid)
                self.vision_forward_calls += 1
                features = self.vision_cache.put(key, (image_embeds, *deepstack))
            image_embeds, *deepstack = features
            if self.config["optimize_inputs"]:
                visual_cpu = torch.where(ids[0] == c.image_token_id)[0]
                indices = visual_cpu.to(self.device)
                image_start = int(visual_cpu[0])
            else:
                indices = torch.where(ids_gpu == c.image_token_id)[0]
                image_start = ids[0].tolist().index(c.image_token_id)
            if image_embeds.shape != embeds[indices].shape:
                raise ValueError("Visual embedding count does not match image placeholders")
            embeds[indices] = image_embeds
        torch.cuda.synchronize()
        stats = {
            "vision_ms": (perf_counter() - start) * 1000,
            "vision_peak_allocated_bytes": torch.cuda.max_memory_allocated(),
            "image_tokens": 0 if indices is None else indices.numel(),
            "prompt_tokens": ids.numel(),
            "rope_delta": delta,
            "vision_cache_hit": cache_hit,
        }
        self.decode_delta = delta
        self.prepared = dict(
            inputs_embeds=embeds,
            visual_indices=indices,
            deepstack=deepstack,
            positions=positions.to(self.device),
            image_embeds=image_embeds,
            image_start=image_start,
        )
        return stats

    def register(self, seq_id, inputs, *, eager=False, geometry=None):
        state = dict(inputs=inputs, geometry=geometry, payload=None, stats={})
        self.states[seq_id] = state
        if eager:
            self.ensure_encoded(seq_id)
        return state

    def ensure_encoded(self, seq_id):
        state = self.states[seq_id]
        if state["payload"] is None:
            state["stats"] = self.prepare(state["inputs"], geometry=state["geometry"])
            state["payload"] = self.prepared
            state["inputs"] = None
            state["geometry"] = None
        return state["payload"]

    def release(self, seq_id):
        self.states.pop(seq_id, None)
        self.prepared = self.batch_prepared = None

    def prepare_prefill(self, seqs):
        ids = super().prepare_prefill(seqs)
        if self.config["optimize_inputs"]:
            # Prompt rows already have embeddings in the request payload. Only
            # recomputed completion rows need another embedding lookup.
            embeds = torch.empty(
                (ids.numel(), self.config["hidden_size"]), device=self.device, dtype=self.dtype
            )
        else:
            embeds = self.model.model.embed_tokens(ids)
        positions, indices, deepstack = [], [], None
        offset = 0
        for seq in seqs:
            payload = self.ensure_encoded(seq.seq_id)
            start = seq.num_cached_tokens
            count = seq.num_scheduled_tokens or (len(seq) - start)
            end, n = start + count, seq.num_prompt_tokens
            prompt_end = min(end, n)
            if start < n:
                embeds[offset : offset + prompt_end - start] = payload["inputs_embeds"][
                    start:prompt_end
                ]
            if self.config["optimize_inputs"] and end > n:
                left = offset + max(0, n - start)
                right = offset + count
                embeds[left:right] = self.model.model.embed_tokens(ids[left:right])
            p = payload["positions"][:, start:prompt_end]
            if end > n:
                tail = (
                    torch.arange(max(start, n), end, device=self.device)
                    + self.states[seq.seq_id]["stats"]["rope_delta"]
                )
                p = torch.cat([p, tail.expand(3, -1)], dim=1)
            positions.append(p)
            visual = payload["visual_indices"]
            if visual is not None:
                # Processor enforces one contiguous image span. Slice it by
                # physical query range; never inject past image rows again.
                first = payload["image_start"]
                left, right = max(start, first), min(end, first + visual.numel())
                if left < right:
                    indices.append(
                        torch.arange(
                            offset + left - start, offset + right - start, device=self.device
                        )
                    )
                    if deepstack is None:
                        deepstack = [[] for _ in payload["deepstack"]]
                    for values, feature in zip(deepstack, payload["deepstack"]):
                        values.append(feature[left - first : right - first])
            offset += count
        get_context().positions = torch.cat(positions, dim=1).contiguous()
        self.batch_prepared = dict(
            inputs_embeds=embeds,
            visual_indices=torch.cat(indices) if indices else None,
            deepstack=[torch.cat(values) for values in deepstack] if deepstack else None,
        )
        return ids

    def _tensor(self, values, dtype=torch.long):
        if not self.config["optimize_inputs"]:
            return super()._tensor(values, dtype)
        # One slot per pack call, reused across steps. A copy-completion event
        # protects pinned host storage even for asynchronous intermediate chunks
        # or callers invoking runner.run directly. Device reuse is stream ordered.
        source = torch.as_tensor(values, dtype=dtype, device="cpu")
        key = (self.input_buffer_cursor, dtype)
        self.input_buffer_cursor += 1
        slot = self.input_buffers.get(key)
        count = source.numel()
        if slot is not None:
            slot[2].synchronize()
        if slot is None or slot[0].numel() < count:
            capacity = max(1, 1 << (count - 1).bit_length()) if count else 1
            slot = (
                torch.empty(capacity, dtype=dtype, pin_memory=True),
                torch.empty(capacity, dtype=dtype, device=self.device),
                torch.cuda.Event(),
            )
            self.input_buffers[key] = slot
        host, device, event = slot
        host_view = host[:count].view(source.shape)
        device_view = device[:count].view(source.shape)
        host_view.copy_(source)
        device_view.copy_(host_view, non_blocking=True)
        event.record(torch.cuda.current_stream(self.device))
        return device_view

    def run(self, *args, **kwargs):
        self.input_buffer_cursor = 0
        return super().run(*args, **kwargs)

    def prepare_decode(self, seqs):
        ids = super().prepare_decode(seqs)
        deltas = self._tensor([self.states[s.seq_id]["stats"]["rope_delta"] for s in seqs])
        positions = get_context().positions + deltas
        get_context().positions = positions.unsqueeze(0).expand(3, -1).contiguous()
        return ids

    @torch.inference_mode()
    def run_model(self, input_ids, is_prefill):
        if is_prefill:
            prepared = self.batch_prepared
            hidden = self.model(
                input_ids,
                inputs_embeds=prepared["inputs_embeds"],
                visual_indices=prepared["visual_indices"],
                deepstack=prepared["deepstack"],
            )
            self.prepared = None
            self.batch_prepared = None
        elif self.enforce_eager:
            hidden = self.model(input_ids)
        else:
            context, values = get_context(), self.graph_vars
            batch = input_ids.size(0)
            graph_size = next(size for size in self.graph_bs if size >= batch)
            values["input_ids"].zero_()
            values["positions"].zero_()
            values["slot_mapping"].fill_(-1)
            values["context_lens"].zero_()
            values["block_tables"].fill_(-1)
            values["input_ids"][:batch].copy_(input_ids)
            values["positions"][:, :batch].copy_(context.positions)
            values["slot_mapping"][:batch].copy_(context.slot_mapping)
            values["context_lens"][:batch].copy_(context.context_lens)
            values["block_tables"][:batch, : context.block_tables.size(1)].copy_(
                context.block_tables
            )
            self.graphs[graph_size].replay()
            self.graph_replays += 1
            self.graph_batch_counts[batch] = self.graph_batch_counts.get(batch, 0) + 1
            hidden = values["outputs"][:batch]
        indices = get_context().logit_indices
        if indices is not None and indices.numel() == 0:
            return None
        return self.model.compute_logits(hidden)

    @torch.inference_mode()
    def capture_cudagraph(self):
        width = math.ceil(self.config["max_model_length"] / self.block_size)
        maximum = min(self.config["max_num_sequences"], self.config["max_num_batched_tokens"])
        self.graph_bs = sorted({n for n in [1, 2, 4, 8, maximum] if n <= maximum})
        values = dict(
            input_ids=torch.zeros(maximum, dtype=torch.long, device=self.device),
            positions=torch.zeros((3, maximum), dtype=torch.long, device=self.device),
            slot_mapping=torch.full((maximum,), -1, dtype=torch.long, device=self.device),
            context_lens=torch.zeros(maximum, dtype=torch.int32, device=self.device),
            block_tables=torch.full((maximum, width), -1, dtype=torch.int32, device=self.device),
            outputs=torch.empty(
                (maximum, self.config["hidden_size"]), dtype=self.dtype, device=self.device
            ),
        )
        try:
            pool = None
            for size in reversed(self.graph_bs):
                set_context(
                    False,
                    slot_mapping=values["slot_mapping"][:size],
                    context_lens=values["context_lens"][:size],
                    block_tables=values["block_tables"][:size],
                    positions=values["positions"][:, :size],
                )
                values["outputs"][:size].copy_(self.model(values["input_ids"][:size]))
                torch.cuda.synchronize()
                graph = torch.cuda.CUDAGraph()
                with torch.cuda.graph(graph, pool=pool):
                    values["outputs"][:size].copy_(self.model(values["input_ids"][:size]))
                pool = graph.pool() if pool is None else pool
                self.graphs[size] = graph
            self.graph_vars = values
        finally:
            reset_context()

    def exit(self):
        self.prepared = None
        self.batch_prepared = None
        self.states.clear()
        self.vision_cache.clear()
        for _, _, event in getattr(self, "input_buffers", {}).values():
            event.synchronize()
        getattr(self, "input_buffers", {}).clear()
        super().exit()
