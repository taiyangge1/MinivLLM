"""Single-image request validation and Qwen3-VL interleaved positions."""

from dataclasses import dataclass
from pathlib import Path

import torch
from PIL import Image


@dataclass(frozen=True)
class MultimodalRequest:
    text: str
    image: str | Path | Image.Image | None = None

    def __post_init__(self):
        if not isinstance(self.text, str) or not self.text.strip():
            raise ValueError("text must be a nonempty string")
        if self.image is not None and not isinstance(self.image, (str, Path, Image.Image)):
            raise ValueError("Step 1-4 supports one local image or PIL image, not batches/videos")


def image_positions(input_ids, grid_thw, *, image_token_id, vision_start_token_id, merge_size):
    """CPU single-request mRoPE positions; decode position = physical index + delta.

    Text and the image grid share the next maximum position. Physical KV slots
    remain monotonically increasing, independent of these 3D rotation positions.
    """
    ids = input_ids.tolist() if isinstance(input_ids, torch.Tensor) else list(input_ids)
    if not ids:
        raise ValueError("Empty multimodal token sequence")
    if grid_thw is None:
        if image_token_id in ids:
            raise ValueError("Image placeholders require image_grid_thw")
        return torch.arange(len(ids)).expand(3, -1).clone(), 0
    grid = torch.as_tensor(grid_thw, device="cpu")
    if grid.shape != (1, 3) or grid.dtype not in (torch.int32, torch.int64):
        raise ValueError("Expected a single integer image grid [1,3]")
    t, h, w = map(int, grid[0])
    if t != 1 or min(h, w) < merge_size or h % merge_size or w % merge_size:
        raise ValueError("Only single images with divisible spatial grids are supported")
    start = ids.index(image_token_id) if image_token_id in ids else -1
    count = h * w // merge_size**2
    if (
        start < 1
        or ids[start - 1] != vision_start_token_id
        or ids.count(image_token_id) != count
        or ids[start : start + count] != [image_token_id] * count
    ):
        raise ValueError("Image placeholders do not match the processor grid")
    height, width = h // merge_size, w // merge_size
    visual = (
        torch.stack(
            [
                torch.zeros(count, dtype=torch.long),
                torch.arange(height).repeat_interleave(width),
                torch.arange(width).repeat(height),
            ]
        )
        + start
    )
    tail = len(ids) - start - count
    next_position = int(visual.max()) + 1
    positions = torch.cat(
        [
            torch.arange(start).expand(3, -1),
            visual,
            (torch.arange(tail) + next_position).expand(3, -1),
        ],
        dim=1,
    )
    return positions, int(positions.max()) + 1 - len(ids)


def processor_inputs(processor, request):
    if not isinstance(request, MultimodalRequest):
        raise ValueError("Expected MultimodalRequest")
    content = []
    if request.image is not None:
        if isinstance(request.image, Image.Image):
            image = request.image.convert("RGB")
        else:
            with Image.open(request.image) as opened:
                image = opened.convert("RGB")
        content.append({"type": "image", "image": image})
    content.append({"type": "text", "text": request.text})
    return processor.apply_chat_template(
        [{"role": "user", "content": content}],
        tokenize=True,
        add_generation_prompt=True,
        return_dict=True,
        return_tensors="pt",
    )


def load_processor(model, min_pixels=1024, max_pixels=200704):
    from transformers import AutoProcessor

    processor = AutoProcessor.from_pretrained(model, local_files_only=True)
    # Qwen2VLImageProcessorFast stores area limits in size. Passing min/max
    # through AutoProcessor kwargs alone does not override this in 4.57.3.
    processor.image_processor.size = {
        "shortest_edge": min_pixels,
        "longest_edge": max_pixels,
    }
    return processor
