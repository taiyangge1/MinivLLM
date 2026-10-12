"""Stream checkpoint tensors through the owning layer's TP-aware loader."""

from pathlib import Path

import torch
from safetensors import safe_open

# HF projection -> (our packed parameter, shard selector).
PACKED_PROJECTIONS = {
    "q_proj": ("qkv_projection", "q"),
    "k_proj": ("qkv_projection", "k"),
    "v_proj": ("qkv_projection", "v"),
    "gate_proj": ("gate_up", 0),
    "up_proj": ("gate_up", 1),
}


def default_weight_loader(param, weight):
    if param.shape != weight.shape:
        raise ValueError(
            f"Shape mismatch: parameter {tuple(param.shape)}, checkpoint {tuple(weight.shape)}"
        )
    param.data.copy_(weight)


def load_weights_from_checkpoint(model, model_name_or_path: str):
    """Fail on missing or incompatible weights rather than infer with garbage.

    Each Q/K/V or gate/up tensor is loaded separately. Concatenating full weights
    then copying them would bypass per-rank slicing and break tensor parallelism.
    """
    path = Path(model_name_or_path).expanduser()
    if not path.is_dir():
        from huggingface_hub import snapshot_download

        path = Path(
            snapshot_download(
                repo_id=model_name_or_path, allow_patterns=["*.safetensors", "*.json"]
            )
        )
    files = sorted(path.glob("*.safetensors"))
    if not files:
        raise ValueError(f"No safetensors checkpoint found in {path}")
    params = dict(model.named_parameters(remove_duplicate=False))
    loaded = set()
    pieces = {}
    with torch.no_grad():
        for file in files:
            with safe_open(file, framework="pt", device="cpu") as checkpoint:
                for name in checkpoint.keys():
                    target = name
                    selector = None
                    for source, (packed, shard) in PACKED_PROJECTIONS.items():
                        if f".{source}." in name:
                            target = name.replace(f".{source}.", f".{packed}.")
                            selector = shard
                            break
                    # RoPE tables are derived buffers, not learned parameters.
                    if target not in params:
                        if name.endswith(".rotary_emb.inv_freq"):
                            continue
                        raise ValueError(f"Unexpected checkpoint parameter: {name}")
                    param = params[target]
                    loader = getattr(param, "weight_loader", default_weight_loader)
                    weight = checkpoint.get_tensor(name)
                    try:
                        if selector is None:
                            loader(param, weight)
                            loaded.add(id(param))
                        else:
                            loader(param, weight, selector)
                            pieces.setdefault(target, set()).add(selector)
                    except Exception as exc:
                        raise ValueError(f"Cannot load {name} into {target}: {exc}") from exc
    for target, seen in pieces.items():
        expected = {"q", "k", "v"} if ".qkv_projection." in target else {0, 1}
        if seen != expected:
            raise ValueError(
                f"Incomplete packed parameter {target}: got {seen}, expected {expected}"
            )
        loaded.add(id(params[target]))
    # Compare identities so tied embeddings only require one checkpoint tensor.
    missing = [name for name, param in model.named_parameters() if id(param) not in loaded]
    if missing:
        raise ValueError(f"Checkpoint did not initialize parameters: {missing}")
    return {name for name, param in params.items() if id(param) in loaded}
