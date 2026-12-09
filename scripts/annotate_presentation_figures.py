#!/usr/bin/env python3
"""Build the annotated figures used by the CIE6053 presentation outline.

Outputs:
    docs/presentation/figs/fig1-request-flow.png
    docs/presentation/figs/fig2-decoder-annotated.png
    docs/presentation/figs/fig3-gpu-pipeline.png

Requires Pillow. Run with:
    uv run --with pillow python scripts/annotate_presentation_figures.py
"""

from __future__ import annotations

import math
from pathlib import Path

from PIL import Image, ImageDraw, ImageFont

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "presentation" / "figs"
SOURCE_DIR = FIG_DIR / "source"

RED = (214, 39, 40)
DARK_RED = (160, 22, 24)
INK = (31, 41, 55)
MUTED = (90, 99, 112)
BLUE = (31, 78, 121)
LIGHT_BLUE = (222, 235, 247)
ORANGE = (244, 177, 131)
LIGHT_ORANGE = (252, 228, 214)
LIGHT_RED = (252, 235, 235)
LIGHT_GRAY = (241, 243, 245)
WHITE = (255, 255, 255)

FONT_CANDIDATES = [
    "/mnt/c/Windows/Fonts/simhei.ttf",
    "/mnt/c/Windows/Fonts/msyh.ttc",
    "/mnt/c/Windows/Fonts/msyhbd.ttc",
    "/usr/share/fonts/truetype/dejavu/DejaVuSans.ttf",
]


def load_font(size: int, *, bold: bool = False) -> ImageFont.FreeTypeFont:
    candidates = FONT_CANDIDATES
    if bold:
        candidates = [
            "/mnt/c/Windows/Fonts/msyhbd.ttc",
            "/mnt/c/Windows/Fonts/simhei.ttf",
            *FONT_CANDIDATES,
        ]
    for path in candidates:
        if Path(path).exists():
            try:
                return ImageFont.truetype(path, size=size, index=0)
            except OSError:
                continue
    return ImageFont.load_default()


def text_box(draw: ImageDraw.ImageDraw, text: str, font: ImageFont.FreeTypeFont):
    box = draw.textbbox((0, 0), text, font=font)
    return box[2] - box[0], box[3] - box[1]


def draw_text_center(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    text: str,
    font: ImageFont.FreeTypeFont,
    fill=INK,
):
    x0, y0, x1, y1 = box
    w, h = text_box(draw, text, font)
    draw.text(((x0 + x1 - w) / 2, (y0 + y1 - h) / 2 - 2), text, font=font, fill=fill)


def draw_label(
    draw: ImageDraw.ImageDraw,
    xy: tuple[int, int],
    lines: list[str],
    *,
    width: int,
    title_font: ImageFont.FreeTypeFont,
    body_font: ImageFont.FreeTypeFont,
    outline=RED,
    fill=WHITE,
    dashed: bool = False,
):
    x, y = xy
    line_h = 34
    height = 18 + line_h * len(lines)
    box = (x, y, x + width, y + height)
    if dashed:
        dashed_rect(draw, box, outline, width=3)
        draw.rectangle(box, fill=fill)
        dashed_rect(draw, box, outline, width=3)
    else:
        draw.rounded_rectangle(box, radius=14, fill=fill, outline=outline, width=3)
    cy = y + 12
    for index, line in enumerate(lines):
        font = title_font if index == 0 else body_font
        color = DARK_RED if index == 0 else INK
        draw.text((x + 14, cy), line, font=font, fill=color)
        cy += line_h
    return box


def draw_arrow(
    draw: ImageDraw.ImageDraw,
    start: tuple[int, int],
    end: tuple[int, int],
    *,
    color=RED,
    width: int = 4,
    head: int = 14,
    dashed: bool = False,
):
    sx, sy = start
    ex, ey = end
    angle = math.atan2(ey - sy, ex - sx)
    line_end = (ex - head * 0.7 * math.cos(angle), ey - head * 0.7 * math.sin(angle))
    if dashed:
        dashed_line(draw, start, line_end, color, width)
    else:
        draw.line([start, line_end], fill=color, width=width)
    left = (
        ex - head * math.cos(angle - math.pi / 7),
        ey - head * math.sin(angle - math.pi / 7),
    )
    right = (
        ex - head * math.cos(angle + math.pi / 7),
        ey - head * math.sin(angle + math.pi / 7),
    )
    draw.polygon([end, left, right], fill=color)


def dashed_line(
    draw: ImageDraw.ImageDraw,
    start: tuple[float, float],
    end: tuple[float, float],
    color,
    width: int,
    dash: int = 12,
    gap: int = 8,
):
    sx, sy = start
    ex, ey = end
    length = math.hypot(ex - sx, ey - sy)
    if length == 0:
        return
    ux, uy = (ex - sx) / length, (ey - sy) / length
    pos = 0.0
    while pos < length:
        seg_end = min(pos + dash, length)
        draw.line(
            [(sx + ux * pos, sy + uy * pos), (sx + ux * seg_end, sy + uy * seg_end)],
            fill=color,
            width=width,
        )
        pos = seg_end + gap


def dashed_rect(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    color,
    *,
    width: int = 3,
    dash: int = 12,
    gap: int = 8,
):
    x0, y0, x1, y1 = box
    dashed_line(draw, (x0, y0), (x1, y0), color, width, dash, gap)
    dashed_line(draw, (x1, y0), (x1, y1), color, width, dash, gap)
    dashed_line(draw, (x1, y1), (x0, y1), color, width, dash, gap)
    dashed_line(draw, (x0, y1), (x0, y0), color, width, dash, gap)


def draw_number(
    draw: ImageDraw.ImageDraw,
    center: tuple[int, int],
    number: str,
    font: ImageFont.FreeTypeFont,
    *,
    radius: int = 16,
):
    x, y = center
    draw.ellipse(
        (x - radius, y - radius, x + radius, y + radius),
        fill=WHITE,
        outline=RED,
        width=3,
    )
    w, h = text_box(draw, number, font)
    draw.text((x - w / 2, y - h / 2 - 2), number, font=font, fill=DARK_RED)


def annotate_fig2():
    source = Image.open(SOURCE_DIR / "fig2-decoder-block.png").convert("RGBA")
    base_w, base_h = source.size
    canvas = Image.new("RGB", (1800, 900), WHITE)
    offset = (300, 60)
    canvas.paste(source, offset, source)
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(24, bold=True)
    body_font = load_font(20)
    small_font = load_font(18)
    tiny_font = load_font(16)
    number_font = load_font(18, bold=True)

    def o(x: int, y: int) -> tuple[int, int]:
        return x + offset[0], y + offset[1]

    # 1) LayerNorm boxes: AWQ input-scale folding.
    for top, bottom in ((88, 144), (314, 369)):
        draw.rounded_rectangle(
            (*o(373, top), *o(749, bottom)), radius=10, outline=RED, width=3
        )
    draw_number(draw, o(385, 78), "1", number_font)

    # 2) QKV and output projections: AWQ W4A16.
    draw.rounded_rectangle((*o(125, 193), *o(265, 227)), radius=8, outline=RED, width=3)
    draw.rounded_rectangle((*o(845, 193), *o(1050, 227)), radius=8, outline=RED, width=3)
    draw_number(draw, o(135, 184), "2", number_font)
    draw_number(draw, o(1053, 184), "2", number_font)

    # 3) FFN block: AWQ W4A16 gate/up/down.
    draw.rounded_rectangle((*o(12, 388), *o(1100, 455)), radius=10, outline=RED, width=3)
    draw_number(draw, o(25, 378), "3", number_font)

    # 4) Attention block: KIVI4 KV + Triton paged attention (dashed).
    dashed_rect(draw, (*o(12, 162), *o(1100, 225)), RED, width=3, dash=10, gap=7)
    draw_number(draw, o(25, 144), "4", number_font)

    # Left labels (AWQ).
    draw_label(
        draw,
        (20, 112),
        ["① AWQ 输入缩放", "折叠进 RMSNorm"],
        width=250,
        title_font=title_font,
        body_font=body_font,
    )
    draw_arrow(draw, (270, 160), o(378, 121), width=4)

    draw_label(
        draw,
        (20, 292),
        ["② AWQ W4A16", "QKV / O 投影", "112 个线性投影"],
        width=250,
        title_font=title_font,
        body_font=body_font,
    )
    draw_arrow(draw, (270, 338), o(130, 210), width=4)

    draw_label(
        draw,
        (20, 500),
        ["③ AWQ W4A16", "FFN gate/up/down", "大 prefill 用 48 MiB", "共享区反量化"],
        width=250,
        title_font=title_font,
        body_font=body_font,
    )
    draw_arrow(draw, (270, 590), o(260, 440), width=4)

    # Right labels (KIVI + summary).
    draw_label(
        draw,
        (1525, 176),
        ["④ KIVI4 KV", "+ Triton 分页注意力", "KV 1568→574 MiB", "（2.73×）"],
        width=255,
        title_font=title_font,
        body_font=body_font,
    )
    draw_arrow(draw, (1525, 236), o(1100, 210), width=4)

    # Summary card.
    summary = (1525, 360, 1780, 560)
    draw.rounded_rectangle(summary, radius=14, fill=LIGHT_RED, outline=RED, width=2)
    draw.text((1545, 376), "容量账本（本模型）", font=title_font, fill=DARK_RED)
    lines = [
        "权重 FP16  4,058 MiB",
        "AWQ       2,064 MiB",
        "",
        "KV  FP16   1,568 MiB",
        "KIVI4       574 MiB",
        "",
        "组合后 32K 可运行",
    ]
    y = 418
    for line in lines:
        draw.text((1545, y), line, font=small_font, fill=INK)
        y += 20

    # Bottom legend.
    legend_y = 735
    draw.line([(40, legend_y), (120, legend_y)], fill=RED, width=5)
    draw.text((135, legend_y - 14), "AWQ 权重量化（W4A16, group=128）", font=small_font, fill=INK)

    dashed_line(draw, (40, legend_y + 48), (120, legend_y + 48), RED, 5)
    draw.text(
        (135, legend_y + 34),
        "KIVI KV 量化（INT4, group=32, FP16 残差窗口）",
        font=small_font,
        fill=INK,
    )

    draw.line([(40, legend_y + 96), (120, legend_y + 96)], fill=MUTED, width=5)
    draw.text(
        (135, legend_y + 82),
        "未标红 = 保持 FP16（视觉塔、Norm 参数、残差）",
        font=small_font,
        fill=MUTED,
    )

    draw.text(
        (980, legend_y - 14),
        "红框 = 本项目优化落点；箭头指向对应模块。",
        font=small_font,
        fill=DARK_RED,
    )
    draw.text(
        (980, legend_y + 34),
        "底图：decoder-only 结构示意；标注为本项目补充。",
        font=tiny_font,
        fill=MUTED,
    )
    draw.text(
        (980, legend_y + 72),
        "KV Cache 不在此图内，而在 attention 的 K/V 读写路径。",
        font=tiny_font,
        fill=MUTED,
    )
    draw.text(
        (980, legend_y + 110),
        "注：① 只表示缩放折叠位置，RMSNorm 参数仍为 FP16。",
        font=tiny_font,
        fill=MUTED,
    )

    # Thin border around the original figure.
    draw.rectangle(
        (offset[0] - 1, offset[1] - 1, offset[0] + base_w, offset[1] + base_h),
        outline=(210, 214, 220),
        width=1,
    )

    out = FIG_DIR / "fig2-decoder-annotated.png"
    canvas.save(out, optimize=True)
    print(f"wrote {out} ({canvas.size[0]}x{canvas.size[1]})")


def card(
    draw: ImageDraw.ImageDraw,
    box: tuple[int, int, int, int],
    title: str,
    lines: list[str],
    *,
    fill: tuple[int, int, int],
    outline: tuple[int, int, int],
    title_font,
    body_font,
):
    draw.rounded_rectangle(box, radius=14, fill=fill, outline=outline, width=2)
    x0, y0, x1, y1 = box
    draw.text((x0 + 16, y0 + 10), title, font=title_font, fill=INK)
    y = y0 + 46
    for line in lines:
        draw.text((x0 + 16, y), line, font=body_font, fill=INK)
        y += 23


def build_fig3():
    canvas = Image.new("RGB", (1800, 1000), WHITE)
    draw = ImageDraw.Draw(canvas)

    title_font = load_font(34, bold=True)
    subtitle_font = load_font(19)
    card_title = load_font(22, bold=True)
    body = load_font(17)
    tiny = load_font(15)
    evidence_title = load_font(20, bold=True)

    draw.text((40, 24), "GPU 计算流程：一次 decode step 在 GPU 上做什么", font=title_font, fill=BLUE)
    draw.text(
        (42, 72),
        "Qwen3-VL-2B + AWQ W4A16 + KIVI4；CUDA Graph 捕获 decode，prefill/chunked 走 eager",
        font=subtitle_font,
        fill=MUTED,
    )

    # CPU column.
    cpu_box = (40, 145, 350, 470)
    draw.rounded_rectangle(cpu_box, radius=16, fill=LIGHT_GRAY, outline=MUTED, width=2)
    draw.text((60, 160), "CPU：Scheduler", font=card_title, fill=INK)
    cpu_lines = [
        "batch / token budget",
        "block table + slot mapping",
        "prefill / decode 组批",
        "KV 不足 → 抢占 / 重算",
        "",
        "只做控制面：",
        "不搬运 K/V 数据",
    ]
    y = 205
    for line in cpu_lines:
        draw.text((60, y), line, font=body, fill=INK)
        y += 25

    # GPU container.
    gpu_box = (390, 130, 1550, 790)
    draw.rounded_rectangle(gpu_box, radius=18, fill=(247, 250, 253), outline=BLUE, width=2)
    draw.text((410, 143), "GPU：ModelRunner（逐层执行）", font=card_title, fill=BLUE)

    # CPU -> GPU arrow.
    draw_arrow(draw, (350, 300), (425, 285), color=MUTED, width=4)
    draw.text((355, 268), "提交", font=tiny, fill=MUTED)

    # Row 1 cards.
    card(
        draw,
        (425, 190, 785, 380),
        "① AWQ W4 GEMM / GEMV",
        [
            "packed W4 + FP16 scales",
            "unpack nibble",
            "→ code * scale + min",
            "M≤2：GEMV；M≥3：GEMM",
            "大 prefill：48 MiB 共享区",
        ],
        fill=LIGHT_ORANGE,
        outline=ORANGE,
        title_font=card_title,
        body_font=body,
    )
    card(
        draw,
        (815, 190, 1175, 410),
        "② Paged Attention",
        [
            "block table 查物理页",
            "来源：raw / FP16 residual",
            "或 packed INT4 页",
            "反量化 → QK^T",
            "→ online softmax → PV",
            "GQA：q_head / n_rep",
        ],
        fill=LIGHT_BLUE,
        outline=BLUE,
        title_font=card_title,
        body_font=body,
    )
    card(
        draw,
        (1205, 190, 1525, 380),
        "③ Split-KV Merge",
        [
            "长上下文切 256-token 段",
            "每段保存 (m, l, acc)",
            "m = max(m_s)",
            "l = Σ exp(m_s-m) l_s",
            "out = Σ exp(m_s-m) a_s / l",
        ],
        fill=LIGHT_ORANGE,
        outline=ORANGE,
        title_font=card_title,
        body_font=body,
    )

    # Row 2 cards.
    card(
        draw,
        (425, 450, 785, 640),
        "④ KV Compress",
        [
            "完整页离开 FP16 残差窗口",
            "min/max → scale / zero",
            "pack 2 × INT4 / byte",
            "写回 paged KV",
        ],
        fill=LIGHT_RED,
        outline=RED,
        title_font=card_title,
        body_font=body,
    )
    card(
        draw,
        (815, 450, 1175, 640),
        "⑤ Sampler（rank 0）",
        [
            "logits → next token",
            "追加 token / 判断 EOS",
            "loop 回 Scheduler",
        ],
        fill=LIGHT_GRAY,
        outline=MUTED,
        title_font=card_title,
        body_font=body,
    )
    card(
        draw,
        (1205, 450, 1525, 640),
        "Memory 侧",
        [
            "W4 weights + scales",
            "KV packed + metadata",
            "+ FP16 residual 窗口",
            "48 MiB shared workspace",
        ],
        fill=LIGHT_BLUE,
        outline=BLUE,
        title_font=card_title,
        body_font=body,
    )

    # Flow arrows inside GPU.
    draw_arrow(draw, (785, 285), (815, 285), color=BLUE, width=3)
    draw_arrow(draw, (1175, 300), (1205, 300), color=BLUE, width=3)
    draw_arrow(draw, (995, 410), (995, 450), color=RED, width=3)

    # Decode loop back to CPU (route outside the kernel cards).
    dashed_line(draw, (995, 640), (995, 700), MUTED, 3)
    dashed_line(draw, (995, 700), (360, 700), MUTED, 3)
    draw_arrow(draw, (360, 700), (360, 475), color=MUTED, width=3, dashed=True)

    # CUDA Graph bracket.
    dashed_rect(draw, (415, 175, 1535, 665), BLUE, width=2, dash=14, gap=8)
    draw.text(
        (1130, 152),
        "CUDA Graph 捕获 decode；prefill 走 eager",
        font=tiny,
        fill=BLUE,
    )

    # Legend.
    legend_y = 720
    for x, color, label in (
        (425, BLUE, "访存"),
        (525, ORANGE, "计算"),
        (625, RED, "压缩/写回"),
        (775, MUTED, "CPU 控制面"),
    ):
        draw.rounded_rectangle((x, legend_y, x + 22, legend_y + 16), radius=4, fill=color)
        draw.text((x + 30, legend_y - 2), label, font=tiny, fill=INK)

    # Evidence cards.
    evidence = [
        ("线性层占 GPU 内核时间", "89.8% / 92.6% / 93.4%", "FP16 / 对称 AWQ / 非对称 AWQ（Qwen3-1.7B）"),
        ("KIVI attention 内核优化", "+20.2% / +16.6%", "1024 token、batch4、4-bit 微基准"),
        ("端到端吞吐（4K/b8）", "29.0 / 52.5 / 45.8 / 117.6 tok/s", "FP16 / AWQ / KIVI4 / 组合"),
    ]
    x = 40
    for title, value, note in evidence:
        box = (x, 820, x + 560, 950)
        draw.rounded_rectangle(box, radius=14, fill=WHITE, outline=(210, 214, 220), width=2)
        draw.text((x + 18, 836), title, font=evidence_title, fill=INK)
        draw.text((x + 18, 870), value, font=load_font(24, bold=True), fill=DARK_RED)
        draw.text((x + 18, 908), note, font=tiny, fill=MUTED)
        x += 580

    draw.text(
        (40, 968),
        "注：89.8–93.4% 为 Qwen3-1.7B 文本模型 profile，不是 Qwen3-VL-2B 的逐内核占比；用于说明线性层是主要 GPU 时间。",
        font=tiny,
        fill=MUTED,
    )

    out = FIG_DIR / "fig3-gpu-pipeline.png"
    canvas.save(out, optimize=True)
    print(f"wrote {out} ({canvas.size[0]}x{canvas.size[1]})")


def copy_fig1():
    source = Image.open(SOURCE_DIR / "fig1-request-flow.png").convert("RGB")
    out = FIG_DIR / "fig1-request-flow.png"
    source.save(out, optimize=True)
    print(f"wrote {out} ({source.size[0]}x{source.size[1]})")


def main():
    FIG_DIR.mkdir(parents=True, exist_ok=True)
    copy_fig1()
    annotate_fig2()
    build_fig3()


if __name__ == "__main__":
    main()
