#!/usr/bin/env python3
"""Build the team-onboarding PDF for the MiniVLLM long image-text project.

Run with:
    uv run --with reportlab python scripts/build_onboarding_pdf.py

The PDF mirrors docs/presentation/intro-onboarding.html but is laid out for A4
print: no sticky navigation, no dark mode, page numbers, and figures sized for
paper.
"""

from __future__ import annotations

from pathlib import Path

from PIL import Image as PILImage
from reportlab.lib import colors
from reportlab.lib.enums import TA_CENTER, TA_LEFT, TA_RIGHT
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle
from reportlab.lib.units import mm
from reportlab.pdfbase import pdfmetrics
from reportlab.pdfbase.ttfonts import TTFont
from reportlab.platypus import (
    BaseDocTemplate,
    Flowable,
    Frame,
    HRFlowable,
    Image,
    KeepTogether,
    PageBreak,
    PageTemplate,
    Paragraph,
    Preformatted,
    Spacer,
    Table,
    TableStyle,
)

ROOT = Path(__file__).resolve().parents[1]
FIG_DIR = ROOT / "docs" / "presentation" / "figs"
OUT = ROOT / "docs" / "presentation" / "小显存长图文推理_组内入门.pdf"

# ---------------------------------------------------------------------------
# Palette: the same cool technical system as the HTML page.
# ---------------------------------------------------------------------------
INK = colors.HexColor("#0f1a1f")
MUTED = colors.HexColor("#52666e")
LINE = colors.HexColor("#cfdadd")
LINE_STRONG = colors.HexColor("#9fb4bb")
ACCENT = colors.HexColor("#1f5f8b")
ACCENT2 = colors.HexColor("#0f6b5c")
ACCENT_SOFT = colors.HexColor("#dcebf3")
SURFACE = colors.white
SURFACE2 = colors.HexColor("#e9f0f2")
CODE_BG = colors.HexColor("#e8eef0")
WARN = colors.HexColor("#8a4508")
WARN_SOFT = colors.HexColor("#f7e9d8")
DANGER = colors.HexColor("#a92c24")
DANGER_SOFT = colors.HexColor("#f6dfdc")
SERIES_WEIGHT = colors.HexColor("#2a78d6")
SERIES_KV = colors.HexColor("#1baf7a")
SERIES_OVER = colors.HexColor("#d03b3b")

# ---------------------------------------------------------------------------
# Fonts: Microsoft YaHei for CJK, Consolas for data and code.
# ---------------------------------------------------------------------------
FONT_DIR = Path("/mnt/c/Windows/Fonts")
pdfmetrics.registerFont(TTFont("YaHei", str(FONT_DIR / "msyh.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("YaHeiBold", str(FONT_DIR / "msyhbd.ttc"), subfontIndex=0))
pdfmetrics.registerFont(TTFont("Consolas", str(FONT_DIR / "consola.ttf")))
pdfmetrics.registerFont(TTFont("ConsolasBold", str(FONT_DIR / "consolab.ttf")))
pdfmetrics.registerFontFamily(
    "YaHei", normal="YaHei", bold="YaHeiBold", italic="YaHei", boldItalic="YaHeiBold"
)
pdfmetrics.registerFontFamily(
    "Consolas",
    normal="Consolas",
    bold="ConsolasBold",
    italic="Consolas",
    boldItalic="ConsolasBold",
)

# ---------------------------------------------------------------------------
# Page geometry.
# ---------------------------------------------------------------------------
PAGE_W, PAGE_H = A4
MARGIN_X = 46
MARGIN_TOP = 54
MARGIN_BOTTOM = 42
CONTENT_W = PAGE_W - 2 * MARGIN_X
CONTENT_H = PAGE_H - MARGIN_TOP - MARGIN_BOTTOM


def style(name: str, **kwargs) -> ParagraphStyle:
    defaults = {
        "fontName": "YaHei",
        "fontSize": 9.6,
        "leading": 15.2,
        "textColor": INK,
        "wordWrap": "CJK",
    }
    defaults.update(kwargs)
    return ParagraphStyle(name, **defaults)


STYLES = {
    "cover_title": style("cover_title", fontSize=35, leading=41, fontName="YaHeiBold", spaceAfter=0),
    "cover_sub": style("cover_sub", fontSize=12.2, leading=19, textColor=MUTED),
    "eyebrow": style("eyebrow", fontSize=7.2, leading=10, textColor=MUTED),
    "h1": style("h1", fontSize=21, leading=27, fontName="YaHeiBold", spaceAfter=3),
    "h2": style("h2", fontSize=15.2, leading=20, fontName="YaHeiBold", spaceBefore=2, spaceAfter=4),
    "h3": style("h3", fontSize=11.8, leading=16, fontName="YaHeiBold", spaceBefore=6, spaceAfter=3),
    "body": style("body", fontSize=9.5, leading=15.2, spaceAfter=5),
    "body_tight": style("body_tight", fontSize=9.2, leading=14.4, spaceAfter=3),
    "lead": style("lead", fontSize=10.0, leading=16.2, textColor=MUTED, spaceAfter=5),
    "tiny": style("tiny", fontSize=7.8, leading=11.8, textColor=MUTED),
    "caption": style("caption", fontSize=7.6, leading=11.2, textColor=MUTED),
    "formula": style("formula", fontName="YaHei", fontSize=8.2, leading=12.6, textColor=INK),
    "quote": style("quote", fontSize=11.0, leading=18.2, textColor=INK),
    "callout": style("callout", fontSize=8.9, leading=14.2, textColor=INK),
    "card_title": style("card_title", fontSize=7.3, leading=9.5, textColor=ACCENT, fontName="YaHeiBold"),
    "card_body": style("card_body", fontSize=8.2, leading=12.8, textColor=MUTED),
    "stat_label": style("stat_label", fontSize=6.8, leading=9, textColor=MUTED),
    "stat_num": style("stat_num", fontSize=11.0, leading=14, fontName="ConsolasBold"),
    "table_header": style("table_header", fontSize=7.0, leading=9, textColor=MUTED),
    "table_cell": style("table_cell", fontSize=8.0, leading=11.2, textColor=INK),
    "table_num": style("table_num", fontSize=8.0, leading=11.2, textColor=INK, fontName="Consolas"),
    "table_num_bold": style(
        "table_num_bold", fontSize=8.0, leading=11.2, textColor=INK, fontName="ConsolasBold"
    ),
    "step_num": style("step_num", fontSize=9.8, leading=12, textColor=ACCENT, fontName="ConsolasBold"),
    "step_text": style("step_text", fontSize=8.2, leading=12.4, textColor=MUTED),
    "bullet": style("bullet", fontSize=8.7, leading=13.4, leftIndent=12, bulletIndent=0),
    "pitch_num": style("pitch_num", fontSize=17, leading=20, textColor=ACCENT, fontName="ConsolasBold"),
    "pitch_text": style("pitch_text", fontSize=9.6, leading=15.2, textColor=INK),
    "label": style("label", fontSize=6.8, leading=9, textColor=MUTED, fontName="YaHeiBold"),
    "footer": style("footer", fontSize=6.6, leading=9, textColor=MUTED),
    "code": style("code", fontName="Consolas", fontSize=7.4, leading=11.4, textColor=INK),
}

# ---------------------------------------------------------------------------
# Small helpers.
# ---------------------------------------------------------------------------


def p(text: str, name: str = "body") -> Paragraph:
    return Paragraph(text, STYLES[name])


def code(text: str) -> str:
    return f'<font name="Consolas" color="#1f5f8b">{text}</font>'


def rule(space_before: float = 0, space_after: float = 8, color=LINE) -> HRFlowable:
    return HRFlowable(
        width="100%",
        thickness=0.6,
        color=color,
        spaceBefore=space_before,
        spaceAfter=space_after,
    )


def section_head(number: str, eyebrow: str, title: str) -> list:
    return [
        rule(space_before=0, space_after=7, color=LINE_STRONG),
        p(
            f'<font name="Consolas" color="#1f5f8b">{number}</font>'
            f'  <font name="Consolas" color="#52666e">{eyebrow}</font>',
            "eyebrow",
        ),
        Spacer(1, 2),
        p(title, "h1"),
        Spacer(1, 2),
    ]


def callout(label: str, paras: list[str], kind: str = "accent") -> Table:
    backgrounds = {"accent": SURFACE2, "warn": WARN_SOFT, "danger": DANGER_SOFT}
    bars = {"accent": ACCENT, "warn": WARN, "danger": DANGER}
    content = [p(label.upper(), "label")]
    for text in paras:
        content.append(Spacer(1, 3))
        content.append(p(text, "callout"))
    table = Table([[content]], colWidths=[CONTENT_W])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), backgrounds[kind]),
                ("LINEBEFORE", (0, 0), (0, -1), 3, bars[kind]),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 8),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return KeepTogether([table])


def formula(text: str) -> Table:
    table = Table([[p(text, "formula")]], colWidths=[CONTENT_W])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SURFACE2),
                ("LINEBEFORE", (0, 0), (0, -1), 2, ACCENT2),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    return KeepTogether([table])


def two_cards(left: tuple[str, list[str]], right: tuple[str, list[str]]) -> Table:
    def cell(item):
        label, paras = item
        content = [p(label, "card_title")]
        for text in paras:
            content += [Spacer(1, 3), p(text, "card_body")]
        return content

    gap = 12
    width = (CONTENT_W - gap) / 2
    table = Table([[cell(left), "", cell(right)]], colWidths=[width, gap, width])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (0, 0), SURFACE),
                ("BACKGROUND", (2, 0), (2, 0), SURFACE),
                ("BOX", (0, 0), (0, 0), 0.5, LINE),
                ("BOX", (2, 0), (2, 0), 0.5, LINE),
                ("LINEABOVE", (0, 0), (0, 0), 2, ACCENT2),
                ("LINEABOVE", (2, 0), (2, 0), 2, ACCENT2),
                ("LEFTPADDING", (0, 0), (0, 0), 9),
                ("RIGHTPADDING", (0, 0), (0, 0), 9),
                ("TOPPADDING", (0, 0), (0, 0), 8),
                ("BOTTOMPADDING", (0, 0), (0, 0), 8),
                ("LEFTPADDING", (2, 0), (2, 0), 9),
                ("RIGHTPADDING", (2, 0), (2, 0), 9),
                ("TOPPADDING", (2, 0), (2, 0), 8),
                ("BOTTOMPADDING", (2, 0), (2, 0), 8),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )
    return table


def data_table(
    header: list[str],
    rows: list[list[str]],
    widths: list[float],
    *,
    highlight: tuple[int, ...] = (),
    numeric: tuple[int, ...] = (),
    bold_rows: tuple[int, ...] = (),
    header_align: tuple[str, ...] | None = None,
    font_sizes: tuple[float, ...] | None = None,
) -> Table:
    header_cells = []
    for index, text in enumerate(header):
        align = (header_align or ("LEFT",) * len(header))[index]
        cell_style = STYLES["table_header"]
        header_cells.append(Paragraph(text, cell_style))
    body = [header_cells]
    for row_index, row in enumerate(rows):
        cells = []
        for col_index, text in enumerate(row):
            style_name = "table_num" if col_index in numeric else "table_cell"
            if row_index in bold_rows and col_index not in numeric:
                text = f"<b>{text}</b>"
            if row_index in bold_rows and col_index in numeric:
                style_name = "table_num_bold"
            cells.append(Paragraph(text, STYLES[style_name]))
        body.append(cells)

    table = Table(body, colWidths=widths, repeatRows=1)
    commands = [
        ("BACKGROUND", (0, 0), (-1, 0), SURFACE2),
        ("LINEBELOW", (0, 0), (-1, 0), 0.8, LINE_STRONG),
        ("LINEBELOW", (0, 1), (-1, -1), 0.35, LINE),
        ("VALIGN", (0, 0), (-1, -1), "TOP"),
        ("LEFTPADDING", (0, 0), (-1, -1), 5),
        ("RIGHTPADDING", (0, 0), (-1, -1), 5),
        ("TOPPADDING", (0, 0), (-1, -1), 4.5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
    ]
    for row_index in highlight:
        commands.append(("BACKGROUND", (0, row_index), (-1, row_index), ACCENT_SOFT))
    table.setStyle(TableStyle(commands))
    return table


def sized_image(path: Path, width: float) -> Image:
    with PILImage.open(path) as im:
        iw, ih = im.size
    return Image(str(path), width=width, height=width * ih / iw)


def figure(path: Path, width: float, label: str, caption: str) -> KeepTogether:
    image = sized_image(path, width)
    frame = Table([[image]], colWidths=[width + 8])
    frame.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    cap = p(f'<font name="YaHeiBold" color="#1f5f8b">{label}</font>  {caption}', "caption")
    return KeepTogether([frame, Spacer(1, 4), cap])


def cmd_block(text: str) -> Table:
    pre = Preformatted(text, STYLES["code"])
    table = Table([[pre]], colWidths=[CONTENT_W])
    table.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), CODE_BG),
                ("LINEBEFORE", (0, 0), (0, -1), 2, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 9),
                ("TOPPADDING", (0, 0), (-1, -1), 7),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 7),
            ]
        )
    )
    return KeepTogether([table])


def pitch_row(number: str, text: str) -> list:
    return [Paragraph(number, STYLES["pitch_num"]), Paragraph(text, STYLES["pitch_text"])]


# ---------------------------------------------------------------------------
# Capacity chart (a custom flowable; drawn at the panel's inner width).
# ---------------------------------------------------------------------------


class BudgetChart(Flowable):
    def __init__(self, width: float):
        super().__init__()
        self.width = width
        self.height = 132

    def wrap(self, available_width, available_height):
        return self.width, self.height

    def _text(self, c, x, y, text, font="YaHei", size=7.0, color=INK, align="left"):
        c.setFont(font, size)
        c.setFillColor(color)
        if align == "right":
            c.drawRightString(x, y, text)
        elif align == "center":
            c.drawCentredString(x, y, text)
        else:
            c.drawString(x, y, text)

    def _swatch(self, c, x, y, kind):
        if kind == "weight":
            c.setFillColor(SERIES_WEIGHT)
            c.rect(x, y, 6, 6, fill=1, stroke=0)
        elif kind == "kv":
            c.setFillColor(SERIES_KV)
            c.rect(x, y, 6, 6, fill=1, stroke=0)
        elif kind == "over":
            c.setFillColor(DANGER_SOFT)
            c.setStrokeColor(SERIES_OVER)
            c.setLineWidth(0.6)
            c.rect(x, y, 6, 6, fill=1, stroke=1)
            c.setStrokeColor(SERIES_OVER)
            c.setLineWidth(0.5)
            for offset in (0, 2, 4):
                c.line(x + offset, y, x + 6, y + 6 - offset)
        elif kind == "budget":
            c.setStrokeColor(INK)
            c.setLineWidth(1.0)
            c.setDash(2, 2)
            c.line(x + 3, y, x + 3, y + 7)
            c.setDash()

    def draw(self):
        c = self.canv
        width = self.width
        top = self.height

        # Legend.
        lx = 0
        ly = top - 9
        for kind, label in (
            ("weight", "权重"),
            ("kv", "KV"),
            ("over", "超出预算"),
        ):
            self._swatch(c, lx, ly, kind)
            self._text(c, lx + 10, ly + 0.5, label, "YaHei", 6.4, MUTED)
            lx += 62
        self._swatch(c, lx, ly, "budget")
        self._text(c, lx + 10, ly + 0.5, "预算线 6,963 MiB", "YaHei", 6.4, MUTED)

        label_w = 58
        total_w = 72
        track_x = label_w
        track_w = width - label_w - total_w - 8
        track_h = 17
        budget_x = track_x + track_w * 0.8704

        def row(center_y, name, sub, weight_frac, kv_frac, over_frac, total, total_note, bad):
            self._text(c, 0, center_y + 1.5, name, "YaHeiBold", 7.4, INK)
            self._text(c, 0, center_y - 7, sub, "YaHei", 6.0, MUTED)
            c.setFillColor(SURFACE2)
            c.setStrokeColor(LINE)
            c.setLineWidth(0.6)
            c.rect(track_x, center_y - track_h / 2, track_w, track_h, fill=1, stroke=1)
            x = track_x
            w = track_w * weight_frac
            c.setFillColor(SERIES_WEIGHT)
            c.rect(x, center_y - track_h / 2, w, track_h, fill=1, stroke=0)
            x += w
            kv_w = track_w * kv_frac
            c.setFillColor(SERIES_KV)
            c.rect(x, center_y - track_h / 2, kv_w, track_h, fill=1, stroke=0)
            x += kv_w
            if over_frac:
                over_w = track_w * over_frac
                c.setFillColor(DANGER_SOFT)
                c.setStrokeColor(SERIES_OVER)
                c.setLineWidth(0.6)
                c.rect(x, center_y - track_h / 2, over_w, track_h, fill=1, stroke=1)
                c.setLineWidth(0.5)
                step = 4
                diag = 0
                while diag < over_w + track_h:
                    c.line(
                        x + min(diag, over_w),
                        center_y - track_h / 2 + max(0, diag - over_w),
                        x + max(0, diag - track_h),
                        center_y - track_h / 2 + min(diag, track_h),
                    )
                    diag += step
            # 1.5 pt white separators between segments.
            c.setStrokeColor(SURFACE)
            c.setLineWidth(1.5)
            if weight_frac:
                c.line(track_x + track_w * weight_frac, center_y - track_h / 2, track_x + track_w * weight_frac, center_y + track_h / 2)
            if kv_frac:
                c.line(track_x + track_w * (weight_frac + kv_frac), center_y - track_h / 2, track_x + track_w * (weight_frac + kv_frac), center_y + track_h / 2)
            # Budget line.
            c.setStrokeColor(INK)
            c.setLineWidth(0.9)
            c.setDash(2, 2)
            c.line(budget_x, center_y - track_h / 2 - 3, budget_x, center_y + track_h / 2 + 3)
            c.setDash()
            # Total at right.
            self._text(c, width, center_y + 2, total, "ConsolasBold", 8.6, INK, "right")
            self._text(c, width, center_y - 7, total_note, "YaHei", 6.2, DANGER if bad else ACCENT2, "right")
            self._text(c, track_x, center_y - track_h / 2 - 11, "", "YaHei", 5.8, MUTED)

        row(top - 36, "FP16", "32K 请求", 0.5073, 0.4480, 0.0849, "7,642", "MiB · 超 679 MiB", True)
        self._text(c, track_x, top - 36 - track_h / 2 - 11, "权重 4,058 · KV 3,584 · 合计 7,642 MiB", "YaHei", 6.1, MUTED)
        row(top - 78, "AWQ+KIVI4", "32K 请求", 0.2580, 0.1640, 0.0, "3,376", "MiB · 余 3,587 MiB", False)
        self._text(c, track_x, top - 78 - track_h / 2 - 11, "权重 2,064 · KV 1,312 · 合计 3,376 MiB", "YaHei", 6.1, MUTED)

        # Axis.
        axis_y = top - 106
        self._text(c, track_x, axis_y, "0", "Consolas", 5.6, MUTED)
        for frac, label in ((0.25, "2,000"), (0.5, "4,000"), (0.75, "6,000")):
            self._text(c, track_x + track_w * frac, axis_y, label, "Consolas", 5.6, MUTED, "center")
        self._text(c, track_x + track_w, axis_y, "8,000 MiB", "Consolas", 5.6, MUTED, "right")
        c.setStrokeColor(LINE_STRONG)
        c.setLineWidth(0.4)
        c.line(track_x, axis_y + 8, track_x + track_w, axis_y + 8)


# ---------------------------------------------------------------------------
# Page frame.
# ---------------------------------------------------------------------------


def on_page(canvas, doc):
    canvas.saveState()
    if doc.page == 1:
        canvas.setFillColor(ACCENT)
        canvas.rect(0, PAGE_H - 8, PAGE_W, 8, fill=1, stroke=0)
        canvas.setFont("YaHei", 6.8)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_X, 27, "2026-11-15 · MiniVLLM 组内入门 · 数据口径见文末")
        canvas.drawRightString(PAGE_W - MARGIN_X, 27, "1")
    else:
        canvas.setFont("YaHei", 7.0)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_X, PAGE_H - 34, "小显存上的长图文推理")
        canvas.setFont("Consolas", 6.8)
        canvas.drawRightString(PAGE_W - MARGIN_X, PAGE_H - 34, "MiniVLLM · TEAM ONBOARDING")
        canvas.setStrokeColor(LINE)
        canvas.setLineWidth(0.5)
        canvas.line(MARGIN_X, PAGE_H - 40, PAGE_W - MARGIN_X, PAGE_H - 40)
        canvas.setFont("YaHei", 6.6)
        canvas.setFillColor(MUTED)
        canvas.drawString(MARGIN_X, 27, "2026-11-15 · 组内入门版，不是最终答辩稿")
        canvas.setFont("Consolas", 6.8)
        canvas.drawRightString(PAGE_W - MARGIN_X, 27, str(doc.page))
    canvas.restoreState()


# ---------------------------------------------------------------------------
# Content.
# ---------------------------------------------------------------------------


def cover() -> list:
    story = []
    story.append(Spacer(1, 6))
    story.append(p("MINIVLLM · TEAM ONBOARDING / FINAL PROJECT", "eyebrow"))
    story.append(Spacer(1, 14))
    story.append(
        p(
            '小显存上的<br/><font color="#1f5f8b">长图文推理</font>',
            "cover_title",
        )
    )
    story.append(Spacer(1, 10))
    story.append(p("AWQ 压权重，KIVI 压 KV：让 32K 长图文在 8 GB 卡上跑起来", "cover_sub"))
    story.append(Spacer(1, 16))

    thesis = Table(
        [
            [
                [
                    p("一句话主线", "label"),
                    Spacer(1, 3),
                    p(
                        "8 GB 卡上，长图文先撞显存容量墙；<b>AWQ 压权重、KIVI 压 KV</b>，组合把 KV 槽位从 10,400 提到 65,536，让 32K 从“初始化拒绝”变成“可运行”。但组合不是全面加速：常规场景，纯 AWQ 往往更合适。",
                        "quote",
                    ),
                ]
            ]
        ],
        colWidths=[CONTENT_W],
    )
    thesis.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SURFACE2),
                ("LINEBEFORE", (0, 0), (0, -1), 3, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 11),
                ("RIGHTPADDING", (0, 0), (-1, -1), 11),
                ("TOPPADDING", (0, 0), (-1, -1), 10),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(thesis)
    story.append(Spacer(1, 18))

    facts = [
        ("模型", "Qwen3-VL-2B-Instruct"),
        ("硬件", "RTX 4060 Laptop · 8 GB"),
        ("方法", "AWQ W4A16 + KIVI4"),
        ("结果", "32K 可运行 · 65,536 KV 槽位"),
        ("代价", "常规场景不一定更快"),
    ]
    fact_rows = []
    for key, value in facts:
        fact_rows.append(
            [
                Paragraph(key, STYLES["stat_label"]),
                Paragraph(value, STYLES["table_cell"]),
            ]
        )
    fact_table = Table(fact_rows, colWidths=[34, 175])
    fact_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 3),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    project_card = Table(
        [
            [
                [
                    p("项目名片", "label"),
                    Spacer(1, 7),
                    fact_table,
                    Spacer(1, 7),
                    p("当前实验是“单图 + 长文本”；视觉塔与 merger 保持 FP16。", "tiny"),
                ]
            ]
        ],
        colWidths=[233],
    )
    project_card.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SURFACE),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LINEABOVE", (0, 0), (-1, -1), 2.5, ACCENT2),
                ("LEFTPADDING", (0, 0), (-1, -1), 10),
                ("RIGHTPADDING", (0, 0), (-1, -1), 10),
                ("TOPPADDING", (0, 0), (-1, -1), 9),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 9),
            ]
        )
    )

    stats = []
    for label, value, note in (
        ("权重显存", "4,058 → 2,064 MiB", "AWQ W4A16，文本解码器"),
        ("KV 显存", "1,568 → 574 MiB", "KIVI4，448 页等容量；2.73×"),
        ("KV 槽位", "10,400 → 65,536", "85% 预算；组合为 2,048 页协议上限"),
    ):
        stats.append(
            [
                p(label, "stat_label"),
                Spacer(1, 2),
                p(value, "stat_num"),
                Spacer(1, 1),
                p(note, "tiny"),
            ]
        )
    stat_table = Table([[item] for item in stats], colWidths=[238])
    stat_table.setStyle(
        TableStyle(
            [
                ("LINEBELOW", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
            ]
        )
    )

    columns = Table(
        [[project_card, "", stat_table]],
        colWidths=[233, 16, 238],
    )
    columns.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(columns)
    story.append(Spacer(1, 18))
    story.append(rule(space_before=0, space_after=8, color=LINE_STRONG))

    toc_items = [
        ("01", "引擎背景"),
        ("02", "模型前向"),
        ("03", "三个课程主题"),
        ("04", "5 句话"),
        ("05", "上手清单"),
    ]
    toc_cells = []
    for number, label in toc_items:
        toc_cells.append(
            [
                Paragraph(number, STYLES["step_num"]),
                Paragraph(label, STYLES["tiny"]),
            ]
        )
    toc = Table([toc_cells], colWidths=[CONTENT_W / 5] * 5)
    toc.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 6),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(toc)
    story.append(Spacer(1, 6))
    story.append(
        p(
            "5 分钟读懂 · 15 分钟上手 · 数据来自本仓库的容量与等容量两组实验；口径见第 10 页。",
            "tiny",
        )
    )
    story.append(PageBreak())
    return story


def page_budget_and_engine() -> list:
    story = []
    panel_header = [
        p("先把账算清楚", "label"),
        Spacer(1, 2),
        p("32K 请求的显存账本", "h2"),
        Spacer(1, 2),
        p(
            "同一张 8 GB 卡，85% 预算约 6,963 MiB。下面是粗略账本，不含激活、视觉编码与显存碎片。",
            "tiny",
        ),
        Spacer(1, 5),
        BudgetChart(CONTENT_W - 24),
        Spacer(1, 2),
        p(
            "KV 3,584 MiB = 32K × 112 KiB；组合 KV 1,312 MiB = 32K × 41 KiB，按 448 页实验的每 token 平均成本估算。",
            "tiny",
        ),
    ]
    panel = Table([[panel_header]], colWidths=[CONTENT_W])
    panel.setStyle(
        TableStyle(
            [
                ("BACKGROUND", (0, 0), (-1, -1), SURFACE),
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 12),
                ("RIGHTPADDING", (0, 0), (-1, -1), 12),
                ("TOPPADDING", (0, 0), (-1, -1), 11),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 10),
            ]
        )
    )
    story.append(panel)
    story.append(Spacer(1, 16))
    story += section_head("01", "BACKGROUND", "MiniVLLM 是什么，一次请求怎么走")
    story.append(
        p(
            "MiniVLLM 是一个面向教学与实验的轻量推理引擎，目标是在 8 GB 消费级显卡上跑通“长上下文 + 多模态”的完整闭环，不是复刻生产级 vLLM。代码约 8.5k 行，测试 47 个文件；分页 KV、分块 prefill、连续批处理、CUDA Graph、AWQ/KIVI、Qwen3-VL 多模态接入都已经跑通。",
            "body",
        )
    )
    story.append(
        p(
            "为什么自己写？因为要能改调度器、block table 和 Triton 内核，才能做“同容量、同负载”的对照实验。后面所有数字可信的前提，是这些路径都在我们自己的引擎里。",
            "body",
        )
    )
    story.append(Spacer(1, 2))
    story.append(
        two_cards(
            (
                "PREFILL",
                [
                    "把输入 prompt 一次（或分块）算完，产出首 token 和这一段的 KV。长文本的 prefill 可以分块，中间块只写 KV，不产生 token。",
                ],
            ),
            (
                "DECODE",
                [
                    "每步只算 1 个新 token，但 attention 要读全部历史 KV。上下文越长，decode 每步读的 KV 越多；这就是长文本的主要代价。",
                ],
            ),
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        formula(
            "112 KiB/token = 28 层 × 2（K 和 V）× 8 个 KV head × 128 维 × 2 字节"
        )
    )
    story.append(
        p(
            "Qwen3-VL-2B 的文本解码器是 28 层、16 个 attention head、8 个 KV head、head_dim 128。按 FP16 存，每 token 的 KV 约 112 KiB；32K 就是 3.5 GiB。",
            "tiny",
        )
    )
    story.append(Spacer(1, 5))
    story.append(
        callout(
            "一句话 takeaway",
            [
                "长文本的代价不在 prefill 这一次性阶段，而在 decode 每步都要读全部历史 KV。分页 KV 让这些历史可以放在不连续的物理页里，也让后面的 KIVI 能按页压缩。",
            ],
        )
    )
    story.append(PageBreak())
    return story


def page_request_flow() -> list:
    story = []
    story.append(p("一次请求怎么走", "h2"))
    story.append(
        p(
            "图 1 只讲主链：请求进来、组批、模型前向、采样、判断是否结束；KV 的读写发生在模型前向里。",
            "lead",
        )
    )

    image = sized_image(FIG_DIR / "fig1-request-flow.png", 174)
    image_frame = Table([[image]], colWidths=[182])
    image_frame.setStyle(
        TableStyle(
            [
                ("BOX", (0, 0), (-1, -1), 0.5, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 4),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    cap = p(
        '<font name="YaHeiBold" color="#1f5f8b">图 1</font>  一次请求在 MiniVLLM 中的生命周期。',
        "caption",
    )
    # Do not put a KeepTogether inside a table cell: ReportLab cannot resolve its
    # height there. Use a nested table for the image + caption instead.
    fig1 = Table([[image_frame], [cap]], colWidths=[182])
    fig1.setStyle(
        TableStyle(
            [
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (0, 0), 0),
                ("BOTTOMPADDING", (0, 0), (0, 0), 0),
                ("TOPPADDING", (0, 1), (0, 1), 4),
            ]
        )
    )

    steps = [
        ("1", "请求进来", "纯文本，或“一张图 + 一段长文本”。当前实验每个请求一张图。"),
        ("2", "Tokenizer / Processor", "文本切成 token；图片先过视觉编码器与 merger，变成视觉 token，再和文本 token 拼在一起。"),
        ("3", "LLMEngine / Scheduler", "请求入队、准入、组批；长输入用 chunked prefill 按 token 预算分块推进。"),
        ("4", "BlockManager", "KV 不是一整块，而是固定大小的物理页；block table 把逻辑块映射到物理页，写入位置 = block_id × block_size + offset。"),
        ("5", "ModelRunner", "逐层执行前向；attention 读分页 KV；采样在 rank 0 完成。"),
        ("6", "Sampler / 汇总", "选出下一个 token，追加到序列，判断 EOS 或长度上限；没结束就回到调度器，结束后汇总并流式返回。"),
    ]
    step_rows = []
    for number, title, body in steps:
        step_rows.append(
            [
                Paragraph(number, STYLES["step_num"]),
                Paragraph(f"<b>{title}</b><br/>{body}", STYLES["step_text"]),
            ]
        )
    step_table = Table(step_rows, colWidths=[15, 292])
    step_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 3.5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4.5),
            ]
        )
    )
    layout = Table([[fig1, "", step_table]], colWidths=[182, 14, CONTENT_W - 196])
    layout.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 0),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(layout)
    story.append(Spacer(1, 7))
    story.append(
        p(
            "图 1 是概念图：实现里 Scheduler 负责组批、token 预算和抢占；LLMEngine 负责请求生命周期、流式输出和汇总。图上的“Scheduler 追加 token、判断是否结束”在代码里由引擎和采样器共同完成。",
            "tiny",
        )
    )
    story.append(PageBreak())
    return story


def page_decoder() -> list:
    story = []
    story += section_head("02", "MODEL", "Decoder-only 前向，优化只落两处")
    story.append(
        p(
            "Decoder-only 模型一层接一层地重复两个模块：Masked Self-Attention 和 FFN，每个模块外面有残差和 LayerNorm。对我们的显存问题来说，只有两类内存最重要：<b>linear 层里的权重</b>，和 <b>attention 里的 KV</b>。AWQ 和 KIVI 正好各管一类。",
            "body",
        )
    )
    story.append(
        figure(
            FIG_DIR / "fig2-decoder-annotated.png",
            CONTENT_W - 10,
            "图 2",
            "decoder-only 前向结构与 4 处优化落点。红框是优化位置，不表示整个模块都被量化。",
        )
    )
    story.append(Spacer(1, 5))
    rows = [
        ("①", "两个 LayerNorm 盒子", "AWQ 的输入缩放折叠进 RMSNorm，推理时不再单独算一次缩放。", "只表示“缩放折叠的位置”；<b>RMSNorm 参数仍然是 FP16</b>，不是把 Norm 量化了。"),
        ("②", "Q、K、V 投影；输出投影", "AWQ W4A16：权重存 INT4，计算时反量化到 FP16 做 GEMM/GEMV。", "文本解码器共 28 层、<b>112 个线性投影</b>；权重 4,058 → 2,064 MiB。"),
        ("③", "FFN 的 gate / up / down", "同样 W4A16；大 prefill 借一个 48 MiB 共享区反量化当前投影，下一个投影覆写。", "小 M 走融合 GEMV/GEMM；大 M 走 Tensor Core 分块。<b>视觉塔与 merger 不量化。</b>"),
        ("④", "Masked Self-Attention 里的 K/V", "KIVI4 存储 KV，Triton 分页注意力边读边反量化；近期 token 留在 FP16 残差窗口。", "KV 1,568 → 574 MiB（<b>2.73×</b>）；4-bit、group=32、残差窗口 64（本轮 Qwen3-VL 口径）。"),
    ]
    story.append(
        KeepTogether(
            [
                data_table(
                    ["#", "位置", "做了什么", "关键数字 / 注意"],
                    [list(row) for row in rows],
                    [20, 102, 184, 197],
                )
            ]
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        two_cards(
            (
                "没量化什么",
                [
                    "视觉编码器与 merger、LayerNorm 参数、残差、Sampler、KV 近期残差窗口都保持 FP16。权重量化只作用于文本解码器。",
                ],
            ),
            (
                "省的是常驻显存",
                [
                    "启动时仍然先加载 FP16 checkpoint，加载峰值不会因为量化而下降；量化省的是加载完成后的常驻权重显存。",
                ],
            ),
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        callout(
            "一句话 takeaway",
            [
                "<b>权重在 linear，KV 在 attention。</b>两类量化正好对应 decoder 的两类内存；图 2 的红框是“优化落点”，不是“整个模块都被量化”。",
            ],
        )
    )
    story.append(PageBreak())
    return story


def page_topics_and_capacity() -> list:
    story = []
    story += section_head("03", "COURSE TOPICS", "三个主题，一条“问题 → 手段 → 执行”的线")
    story.append(
        p(
            "课程要求至少覆盖 3 个主题。我们不是并列讲三块，而是把 <b>Memory Bottlenecks</b> 当问题，把 <b>Quantization</b> 当手段，把 <b>GPU/XPU for AI Acceleration</b> 当执行层。老师问“你们到底覆盖了哪几个主题”时，就按这张表回答。",
            "body",
        )
    )
    topic_rows = [
        ("Memory Bottlenecks", "权重占用显存，KV Cache 随上下文和并发增长；容量不足会导致抢占和重算。", "四种配置的缓存容量、抢占次数、重算 token；32K 拒绝 / 完成。"),
        ("Quantization", "AWQ 压缩权重，KIVI 压缩 KV Cache；组合后为长上下文释放空间。", "FP16、AWQ、KIVI、组合四组对照；32K 请求完成结果；408 条质量子集。"),
        ("GPU/XPU for AI Acceleration", "在 GPU 上实现推理；自写 Triton 注意力内核处理分页缓存，并在读取量化缓存后做反量化计算。", "一张 GPU 计算流程图；线性层占比、反量化耗时、KIVI 内核优化、端到端吞吐。"),
    ]
    story.append(
        KeepTogether(
            [
                data_table(
                    ["PDF 中的课程主题", "我们的项目讲什么", "展示的证据"],
                    [list(row) for row in topic_rows],
                    [92, 190, 221],
                )
            ]
        )
    )
    story.append(Spacer(1, 9))
    story.append(p("3.1 不是算不动，是放不下", "h2"))
    story.append(
        p(
            "FP16 权重 4,058 MiB，32K 的 KV 3,584 MiB，加起来 7,642 MiB；85% 预算只有约 6,963 MiB。超了 679 MiB，所以 FP16 在初始化阶段就主动拒绝，而不是跑到一半 CUDA OOM。",
            "body",
        )
    )
    capacity_rows = [
        ("FP16", "325", "10,400", "11,334", "4,125,450", "初始化拒绝"),
        ("AWQ", "886", "28,352", "1,456", "977,152", "初始化拒绝"),
        ("KIVI4", "965", "30,880", "883", "682,912", "初始化拒绝"),
        ("<b>AWQ + KIVI4</b>", "2,048", "65,536", "0", "0", "<b>完成，59.92 / 60.24 s</b>"),
    ]
    story.append(
        KeepTogether(
            [
                data_table(
                    ["配置", "KV 页", "KV 槽位", "抢占次数", "重算 token", "32K + 512"],
                    [list(row) for row in capacity_rows],
                    [91, 48, 56, 58, 76, 174],
                    highlight=(4,),
                    numeric=(1, 2, 3, 4),
                    bold_rows=(3,),
                )
            ]
        )
    )
    story.append(
        p(
            "4K 输入 / batch 8 / 512 输出 / 64 条请求；32K 为单请求另测。上表“拒绝”是初始化时检查到现有 KV 容量小于完整上下文，运行时主动报告 <font name=\"Consolas\" color=\"#1f5f8b\">insufficient_kv_capacity</font>，不是 CUDA OOM。65,536 是 2,048 页协议上限，不是硬件极限。32K 的 59.92 / 60.24 秒是显式预热后的纯文本 / 图文两条请求；首次调用另有 475.51 秒的 JIT 长度特化问题，见文末边界。",
            "tiny",
        )
    )
    story.append(Spacer(1, 7))
    story.append(p("容量不足时，引擎不会直接崩：它先抢占，再重算", "h3"))
    flow_cells = []
    steps = [
        ("KV 不够", "新请求或 decode 需要更多页"),
        ("选受害请求", "按策略挑一个在跑的请求"),
        ("释放 KV", "保留完整 token 历史，释放物理页"),
        ("之后重算", "重新 prefill 这段历史，再继续 decode"),
    ]
    for index, (title, body) in enumerate(steps):
        flow_cells.append(
            [
                Paragraph(f"<b>{title}</b><br/>{body}", STYLES["table_cell"]),
            ]
        )
        if index < len(steps) - 1:
            flow_cells.append(
                [
                    Paragraph(
                        '<font name="Consolas" color="#52666e">→</font>',
                        ParagraphStyle("arrow", fontName="Consolas", fontSize=10, leading=12, alignment=TA_CENTER),
                    )
                ]
            )
    flow_widths = []
    step_w = 110
    arrow_w = 18
    for index in range(len(flow_cells)):
        flow_widths.append(step_w if index % 2 == 0 else arrow_w)
    flow = Table([flow_cells], colWidths=flow_widths)
    flow_style = [
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("LEFTPADDING", (0, 0), (-1, -1), 4),
        ("RIGHTPADDING", (0, 0), (-1, -1), 4),
        ("TOPPADDING", (0, 0), (-1, -1), 6),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
    ]
    for index in range(0, len(flow_cells), 2):
        flow_style += [
            ("BACKGROUND", (index, 0), (index, 0), SURFACE),
            ("BOX", (index, 0), (index, 0), 0.5, LINE),
        ]
    flow.setStyle(TableStyle(flow_style))
    story.append(flow)
    story.append(Spacer(1, 7))
    story.append(
        callout(
            "为什么吞吐会掉",
            [
                "FP16 在 4K/b8 主测里发生 11,334 次抢占、4,125,450 个 token 重算；纯 AWQ 仍有 1,456 次、977,152 个 token。组合把两者都降到 0，所以 117.61 tok/s 的收益主要来自“避免重算”，不是“内核普遍更快”。",
            ],
            "warn",
        )
    )
    story.append(PageBreak())
    return story


def page_quantization() -> list:
    story = []
    story.append(p("3.2 一个压权重，一个压 KV", "h2"))
    story.append(
        p(
            "AWQ 管固定成本（权重），KIVI 管可变成本（KV）。两项叠加，才够 32K 的空间。",
            "lead",
        )
    )
    story.append(
        two_cards(
            (
                "AWQ · 压权重",
                [
                    "激活感知的逐通道缩放：把线性计算写成 (X S^-1)(W S)^T，用校准数据搜索更适合低位宽的通道尺度。本模型 group=128、W4A16，文本解码器 112 个线性投影。",
                    "Qwen3-VL 产物用 64 张真实图片 + 4 条文本校准；输入缩放折叠进 RMSNorm / SiLU，推理时不再单独算。权重 4,058 → 2,064 MiB。",
                ],
            ),
            (
                "KIVI · 压 KV",
                [
                    "K 在页内沿 token 轴分组，V 在 token 内沿特征轴分组；4-bit、group=32，近期 token 留在 FP16 残差窗口（本轮为 64）。",
                    "分页 KV 让每页可以独立压缩；attention 内核边读边反量化。KV 1,568 → 574 MiB（packed 392 + metadata 98 + residual 84），2.73×。",
                ],
            ),
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        formula(
            "FP16：4,058 MiB 权重 + 1,568 MiB KV　→　AWQ + KIVI4：2,064 + 574 MiB"
        )
    )
    story.append(
        p(
            "上表是 448 页等容量实验的实测值；32K 账本用每 token 平均成本估算，两个口径不要混着引用。",
            "tiny",
        )
    )
    story.append(Spacer(1, 5))
    story.append(p("四组对照：容量过载时，组合最快", "h3"))
    throughput_rows = [
        ("FP16", "29.02", "75.30", "68.30", "408/408"),
        ("AWQ", "52.52", "71.45", "65.90", "233/408"),
        ("KIVI4", "45.79", "75.95", "67.95", "378/408"),
        ("<b>AWQ + KIVI4</b>", "<b>117.61</b>", "70.95", "65.30", "234/408"),
    ]
    story.append(
        KeepTogether(
            [
                data_table(
                    ["配置", "吞吐 tok/s", "VQAv2", "TextVQA", "逐 token 一致"],
                    [list(row) for row in throughput_rows],
                    [128, 96, 80, 80, 119.28],
                    highlight=(4,),
                    numeric=(1, 2, 3, 4),
                    bold_rows=(3,),
                )
            ]
        )
    )
    story.append(
        p(
            "4K 输入 / batch 8 / 512 输出 / 64 条请求；四方案各自用满 85% 预算。组合相对“过载纯 AWQ”是 2.24×（117.61 / 52.52），不是相对 FP16 的普遍加速。质量是 408 条真实图文工程子集，不是 VQAv2 / TextVQA 官方全量成绩；AWQ 使 VQAv2 / TextVQA 分别 −3.85 / −2.40 个百分点，KIVI4 为 +0.65 / −0.35，组合为 −4.35 / −3.00。",
            "tiny",
        )
    )
    story.append(Spacer(1, 6))
    story.append(
        callout(
            "反例：把并发降到容量安全线",
            [
                "同样 16 条 4K 请求、512 输出，把纯 AWQ 的并发降到安全的 6：<b>140.21 tok/s</b>；组合用并发 8：<b>124.23 tok/s</b>，组合反而慢 <b>11.39%</b>。所以“什么时候用”比“用了多快”更重要。",
            ],
            "danger",
        )
    )
    story.append(Spacer(1, 7))
    story.append(
        two_cards(
            (
                "常规场景",
                [
                    "容量放得下：优先纯 AWQ。它的吞吐更好，代价是 VQA / OCR 的质量损失；具体是否可接受要看任务。",
                ],
            ),
            (
                "容量受限",
                [
                    "单请求 32K 放不下，或需要更多并发常驻 KV：用 AWQ + KIVI4。它的价值是“放得下”，不是“全面更快”。",
                ],
            ),
        )
    )
    story.append(Spacer(1, 12))
    story.append(p("两组实验口径，引用数字前先分清", "h3"))
    story.append(
        two_cards(
            (
                "口径 A｜容量受限",
                [
                    "每组各自用满 85% 显存预算，KV 页数随压缩率变化，允许抢占发生。测的是“真实部署能跑多快”：本页四组吞吐和 32K 完成时间都是这一口径。",
                ],
            ),
            (
                "口径 B｜等容量",
                [
                    "四组都固定 448 页 KV、零抢占，只留下内核和反量化的差异。测的是“量化本身快不快”：KV 574 MiB 和 batch 1/8 的 0.972 / 0.896 倍来自这里。",
                ],
            ),
        )
    )
    story.append(PageBreak())
    return story


def page_gpu() -> list:
    story = []
    story.append(p("3.3 压缩后的数据，怎么在 GPU 上算", "h2"))
    story.append(
        p(
            "量化只负责“存得小”；要计算，GPU 必须把 INT4 解包、反量化。如果先展开成完整 FP16 再算，显存收益就没了；所以反量化要融进 kernel，边读边算。",
            "lead",
        )
    )
    story.append(
        figure(
            FIG_DIR / "fig3-gpu-pipeline.png",
            CONTENT_W - 10,
            "图 3",
            "一次 decode step 在 GPU 上做什么。CPU 只做控制面，GPU 负责反量化、分页注意力、split-KV 归并和压缩写回。",
        )
    )
    story.append(Spacer(1, 5))
    gpu_rows = [
        ("①", "AWQ W4 GEMM / GEMV", "packed W4 → unpack nibble → code × scale + min → FP16 GEMM/GEMV；M≤2 走 GEMV，M≥3 走 GEMM；大 prefill 用 48 MiB 共享区。", "权重是压缩的，计算是 FP16。"),
        ("②", "Paged Attention", "block table 查物理页；按来源选 raw / FP16 residual / packed INT4；反量化 → QK^T → online softmax → PV；GQA 做 q_head / n_rep 映射。", "边读边解压，不展开整张 KV。"),
        ("③", "Split-KV Merge", "长上下文切 256-token 段；每段保存 (m, l, acc)；最后按 online softmax 归并。", "长序列分段算，结果等价。"),
        ("④", "KV Compress", "完整页离开 FP16 残差窗口后，求 min/max → scale/zero → 每字节打包 2 个 INT4 → 写回 paged KV。", "新 token 先留 FP16，旧页再压缩。"),
        ("⑤", "Sampler（rank 0）", "logits → next token；追加 token / 判断 EOS；循环回 Scheduler。", "decode 循环的出口。"),
    ]
    story.append(
        KeepTogether(
            [
                data_table(
                    ["#", "阶段", "关键动作", "一句话"],
                    [list(row) for row in gpu_rows],
                    [20, 96, 236, 151],
                )
            ]
        )
    )
    story.append(Spacer(1, 7))
    evidence = [
        ("89.8 / 92.6 / 93.4%", "线性层占 GPU 内核时间（FP16 / 对称 AWQ / 非对称 AWQ，Qwen3-1.7B profile）。说明优化线性层有意义；不是 Qwen3-VL-2B 的逐层占比。"),
        ("10.8–11.2 ms", "权重反量化耗时 / prefill step（Nsight 时间线）。反量化有成本，所以组合不是“免费加速”。"),
        ("+20.2% / +16.6%", "KIVI attention 内核优化（Qwen3-0.6B / TinyLlama-1.1B，1024 token、batch 4、4-bit 微基准）。方向有效，不是 Qwen3-VL-2B 端到端提升。"),
    ]
    evidence_cells = []
    for value, text in evidence:
        evidence_cells.append([p(value, "stat_num"), Spacer(1, 2), p(text, "tiny")])
    evidence_table = Table([evidence_cells], colWidths=[(CONTENT_W - 20) / 3] * 3)
    evidence_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEABOVE", (0, 0), (0, 0), 2, ACCENT),
                ("LINEABOVE", (1, 0), (1, 0), 2, ACCENT),
                ("LINEABOVE", (2, 0), (2, 0), 2, ACCENT),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 0),
            ]
        )
    )
    story.append(evidence_table)
    story.append(Spacer(1, 7))
    story.append(
        callout(
            "一句话 takeaway",
            [
                "量化把数据变小，Triton 内核把“变小”变成“能算”；但反量化本身有成本，端到端是否更快，取决于容量是不是过载。",
            ],
        )
    )
    story.append(PageBreak())
    return story


def page_pitch() -> list:
    story = []
    story += section_head("04", "PITCH", "5 句话讲完这个项目")
    rows = [
        pitch_row("1", "<b>我们在 8 GB 卡上跑 Qwen3-VL-2B 的长图文推理。</b>单图 + 长文本，目标是让 32K 上下文能跑起来。"),
        pitch_row("2", "<b>32K 放不下。</b>FP16 权重 4,058 MiB，32K KV 3,584 MiB，合计 7,642 MiB，超过约 6,963 MiB 的 85% 预算。"),
        pitch_row("3", "<b>两条量化路线。</b>AWQ 把权重压到 2,064 MiB；KIVI4 把 KV 压到 574 MiB（2.73×）。"),
        pitch_row("4", "<b>组合让 32K 可运行。</b>KV 槽位从 10,400 提到 65,536；32K + 512 输出预热后 59.92 / 60.24 秒，零抢占、零重算。"),
        pitch_row("5", "<b>但组合不是全面加速。</b>常规容量下，纯 AWQ 安全并发 140.21 tok/s，组合 124.23 tok/s，慢 11.39%。"),
    ]
    pitch_table = Table(rows, colWidths=[28, CONTENT_W - 28])
    pitch_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 4),
                ("TOPPADDING", (0, 0), (-1, -1), 6),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 8),
            ]
        )
    )
    story.append(pitch_table)
    story.append(Spacer(1, 8))
    story.append(
        callout(
            "如果只记一句",
            [
                "组合的价值是<b>“放得下”</b>，不是<b>“全面加速”</b>。常规场景优先纯 AWQ；单请求放不下、或需要更多常驻 KV 时，再上组合。",
            ],
            "warn",
        )
    )
    story.append(Spacer(1, 10))
    story.append(p("三个不要误解", "h3"))
    story.append(
        callout(
            "口径提醒",
            [
                "<b>2.24× 不是内核普遍加速。</b>它是“4K、batch 8、容量过载”下相对纯 AWQ 的端到端吞吐比；纯 AWQ 当时发生了 1,456 次抢占和 977,152 个 token 重算。",
                "<b>KIVI 主要省容量，不是省时间。</b>等容量下 KIVI4 在 batch 1/8 是 FP16 的 0.972 / 0.896 倍；它的价值是让 32K 放得下。",
                "<b>AWQ 只压文本解码器。</b>视觉塔与 merger 保持 FP16；32K 的 65,536 槽位是 2,048 页协议上限，不是硬件极限。",
            ],
            "danger",
        )
    )
    story.append(Spacer(1, 12))
    story.append(p("可能被追问的三句", "h3"))
    qa = [
        (
            "为什么不直接用 vLLM，或者换一张 24 GB 的卡？",
            "目标是 8 GB 消费卡。更重要的是，只有调度器、block table 和 Triton 内核都在自己手里，才能做“同容量、同负载”的对照实验。",
        ),
        (
            "为什么组合既能快 2.24×，又会慢 11.39%？",
            "快的那次是容量过载：组合避免了 1,456 次抢占和 977,152 个 token 重算。慢的那次是等容量：两边都放得下，反量化就变成纯开销。",
        ),
        (
            "4-bit 质量掉多少，能接受吗？",
            "408 条工程子集上，AWQ 的 VQAv2 / TextVQA 是 −3.85 / −2.40 个百分点，KIVI 是 +0.65 / −0.35，组合是 −4.35 / −3.00；这不是官方全量成绩，回答要带口径。",
        ),
    ]
    qa_rows = [[Paragraph(f"<b>{q}</b>", STYLES["table_cell"]), p(a, "table_cell")] for q, a in qa]
    qa_table = Table(qa_rows, colWidths=[148, CONTENT_W - 148])
    qa_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
                ("LINEBEFORE", (1, 0), (1, -1), 1.4, LINE_STRONG),
                ("LEFTPADDING", (0, 0), (0, -1), 0),
                ("LEFTPADDING", (1, 0), (1, -1), 9),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 5),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(qa_table)
    story.append(PageBreak())
    return story


def page_onboarding() -> list:
    story = []
    story += section_head("05", "ONBOARDING", "队友上手清单")
    story.append(p("先读什么", "h3"))
    reads = [
        ("1", "<b>这份页面</b>：图 1、图 2、三个主题表，先把“问题 → 手段 → 执行”串起来。"),
        ("2", "<b><font name=\"Consolas\" color=\"#1f5f8b\">docs/awq.md</font> / <font name=\"Consolas\" color=\"#1f5f8b\">docs/kivi.md</font></b>：算法、校准口径、实现边界。注意 AWQ 的 32 条文本校准是 Qwen3-0.6B/1.7B/TinyLlama 口径，Qwen3-VL 是 64 图 + 4 文本，不要混用。"),
        ("3", "<b><font name=\"Consolas\" color=\"#1f5f8b\">benchmarks/multimodal/results/capacity_quantization.md</font></b>：容量、抢占、重算、32K、安全并发反例。"),
        ("4", "<b><font name=\"Consolas\" color=\"#1f5f8b\">benchmarks/multimodal/results/mixed_quantization.md</font></b>：448 页等容量对照、408 条质量、显存细分。"),
    ]
    read_rows = [[Paragraph(n, STYLES["step_num"]), p(t, "body_tight")] for n, t in reads]
    read_table = Table(read_rows, colWidths=[18, CONTENT_W - 18])
    read_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LEFTPADDING", (0, 0), (-1, -1), 0),
                ("RIGHTPADDING", (0, 0), (-1, -1), 0),
                ("TOPPADDING", (0, 0), (-1, -1), 2),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 3),
            ]
        )
    )
    story.append(read_table)
    story.append(Spacer(1, 7))
    story.append(p("代码地图", "h3"))
    code_rows = [
        ("<font name=\"Consolas\">engine/llm_engine.py</font><br/><font name=\"Consolas\">engine/scheduler.py</font><br/><font name=\"Consolas\">engine/block_manager.py</font>", "请求生命周期、组批、token 预算、抢占、分页 KV 分配。"),
        ("<font name=\"Consolas\">engine/model_runner.py</font>", "GPU 执行、逐层前向、采样在 rank 0、CUDA Graph 的捕获范围。"),
        ("<font name=\"Consolas\">layers/awq.py</font><br/><font name=\"Consolas\">layers/w4_layout.py</font><br/><font name=\"Consolas\">layers/linear.py</font>", "W4 打包 / 解包、scale、反量化、GEMV/GEMM 分派、48 MiB 共享区。"),
        ("<font name=\"Consolas\">layers/kivi.py</font><br/><font name=\"Consolas\">layers/kivi_attention.py</font><br/><font name=\"Consolas\">engine/kivi_pages.py</font>", "KIVI 的页内分组、残差窗口、分页读取、split-KV 在线 softmax。"),
        ("<font name=\"Consolas\">multimodal/</font>", "Qwen3-VL 的视觉编码、merger、Interleaved-MRoPE、视觉 token 拼接。"),
        ("<font name=\"Consolas\">tests/</font>", "47 个测试文件；CPU CI 不需要 GPU，GPU 回归见 README。"),
    ]
    story.append(
        data_table(
            ["路径", "看什么"],
            [list(row) for row in code_rows],
            [215, 288],
            font_sizes=(7.2, 8.0),
        )
    )
    story.append(Spacer(1, 8))
    story.append(p("跑起来", "h3"))
    story.append(cmd_block("uv sync\nuv run python -m unittest discover -s tests -v\nuv run ruff check ."))
    story.append(
        p(
            "CPU 检查不需要 GPU。GPU 回归、参考模型对齐和质量评测的完整命令见 README.md；跑实验前先确认显存里没有别的进程。",
            "tiny",
        )
    )
    story.append(Spacer(1, 7))
    story.append(p("按角色读", "h3"))
    roles = [
        ("做 PPT", "图 1、图 2、三个主题表、两张结果表。每页只留一个结论，数字用本页的表格。"),
        ("做数据", "3.1 和 3.2，再读两份报告。先分清“容量受限协议”和“448 页等容量协议”。"),
        ("做 GPU 页", "3.3、图 3、layers/ 下的 AWQ / KIVI 实现。讲清楚“解包、反量化、归并”三步。"),
        ("答辩", "04 的 5 句话 + 三个不要误解。边界问题照文末回答，不要临场加码。"),
    ]
    role_cells = []
    for title, text in roles:
        role_cells.append([p(title, "card_title"), Spacer(1, 2), p(text, "tiny")])
    role_table = Table(
        [[role_cells[0], "", role_cells[1]], [role_cells[2], "", role_cells[3]]],
        colWidths=[(CONTENT_W - 16) / 2, 16, (CONTENT_W - 16) / 2],
    )
    role_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBEFORE", (0, 0), (0, 1), 2, ACCENT2),
                ("LINEBEFORE", (2, 0), (2, 1), 2, ACCENT2),
                ("LEFTPADDING", (0, 0), (-1, -1), 8),
                ("RIGHTPADDING", (0, 0), (-1, -1), 8),
                ("TOPPADDING", (0, 0), (-1, -1), 3),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 6),
            ]
        )
    )
    story.append(role_table)
    story.append(PageBreak())
    return story


def page_reference() -> list:
    story = []
    story.append(p("术语速查", "h2"))
    terms = [
        ("prefill", "把输入 prompt 算完，产出首 token 和这一段 KV；长输入可以分块。"),
        ("decode", "每步只算 1 个新 token，但 attention 要读全部历史 KV。"),
        ("KV Cache", "attention 缓存的历史 K/V，避免 decode 每步重算整个前缀。"),
        ("paged KV", "KV 按固定大小的物理页管理，block table 做逻辑块到物理页的映射。"),
        ("抢占 / 重算", "KV 不够时释放某个请求的 KV，但保留 token 历史；之后重新 prefill。"),
        ("W4A16", "权重 4-bit 存储，激活 / 计算 FP16；不是 INT4 Tensor Core。"),
        ("group size", "量化时一组共享一个 scale 的通道数；AWQ 用 128，KIVI 用 32。"),
        ("残差窗口", "最近若干 token 的 KV 仍存 FP16，不压，用来保质量。"),
        ("split-KV", "长上下文切成多段并行算 attention，再用 online softmax 归并。"),
        ("GQA", "多个 query head 共享一个 KV head；本模型 16 个 Q head、8 个 KV head。"),
        ("TTFT / TPOT", "首 token 时间 / 每输出 token 时间；长上下文主要看 TTFT 和 decode 的 KV 读。"),
    ]
    term_rows = []
    for term, definition in terms:
        term_rows.append(
            [
                Paragraph(
                    f'<font color="#1f5f8b">{term}</font>',
                    STYLES["table_cell"],
                ),
                p(definition, "table_cell"),
            ]
        )
    term_table = Table(term_rows, colWidths=[92, CONTENT_W - 92], repeatRows=0)
    term_table.setStyle(
        TableStyle(
            [
                ("VALIGN", (0, 0), (-1, -1), "TOP"),
                ("LINEBELOW", (0, 0), (-1, -1), 0.35, LINE),
                ("LEFTPADDING", (0, 0), (-1, -1), 5),
                ("RIGHTPADDING", (0, 0), (-1, -1), 5),
                ("TOPPADDING", (0, 0), (-1, -1), 4),
                ("BOTTOMPADDING", (0, 0), (-1, -1), 4),
            ]
        )
    )
    story.append(term_table)
    story.append(Spacer(1, 9))
    story.append(p("边界，先记在 PPT 上", "h2"))
    boundaries = [
        "32K 只证明“可运行”，没有做 32K 长文质量评测；质量结论基于 408 条工程子集，不是官方全量。",
        "首次 32K 调用 475.51 秒，定位为 block-table 宽度变化触发的 JIT 长度特化；本轮未修复，报告里单列。",
        "未测 XPU；GPU 结果是 RTX 4060 Laptop 8 GB、单机、未锁频。",
        "FP16 / AWQ / KIVI4 的 32K 是初始化容量拒绝，不是 CUDA OOM；65,536 是协议上限，不是硬件极限。",
        "当前实验是单图 + 长文本；多图、视频、HTTP 服务、W4A16 多卡都不在结论范围内。",
    ]
    for text in boundaries:
        story.append(Paragraph(text, STYLES["bullet"], bulletText="•"))
    story.append(Spacer(1, 10))
    story.append(
        callout(
            "收尾",
            [
                "常规场景先用纯 AWQ，放不下再上组合。组合的价值是“放得下”，不是“全面加速”。",
            ],
        )
    )
    story.append(Spacer(1, 12))
    story.append(rule(space_before=0, space_after=6, color=LINE_STRONG))
    story.append(
        p(
            "<b>数据来源</b>：docs/MiniVLLM项目技术报告.md；benchmarks/multimodal/results/capacity_quantization.md；benchmarks/multimodal/results/mixed_quantization.md；docs/awq.md；docs/kivi.md。",
            "tiny",
        )
    )
    story.append(
        p(
            "<b>图</b>：docs/presentation/figs/fig1-request-flow.png、fig2-decoder-annotated.png、fig3-gpu-pipeline.png。图 2 的红框与箭头为本项目补充。",
            "tiny",
        )
    )
    story.append(p("最后更新：2026-11-15 · 组内入门版，不是最终答辩稿。", "tiny"))
    return story


def build() -> None:
    doc = BaseDocTemplate(
        str(OUT),
        pagesize=A4,
        leftMargin=MARGIN_X,
        rightMargin=MARGIN_X,
        topMargin=MARGIN_TOP,
        bottomMargin=MARGIN_BOTTOM,
        title="小显存上的长图文推理",
        author="MiniVLLM 项目组",
        subject="8 GB 显卡上的 AWQ + KIVI 长图文推理：组内入门",
        creator="ReportLab",
    )
    frame = Frame(
        MARGIN_X,
        MARGIN_BOTTOM,
        CONTENT_W,
        CONTENT_H,
        id="main",
        leftPadding=0,
        rightPadding=0,
        topPadding=0,
        bottomPadding=0,
    )
    doc.addPageTemplates([PageTemplate(id="main", frames=[frame], onPage=on_page)])

    story = []
    story += cover()
    story += page_budget_and_engine()
    story += page_request_flow()
    story += page_decoder()
    story += page_topics_and_capacity()
    story += page_quantization()
    story += page_gpu()
    story += page_pitch()
    story += page_onboarding()
    story += page_reference()
    doc.build(story)
    print(f"wrote {OUT} ({OUT.stat().st_size / 1024:.1f} KiB)")


if __name__ == "__main__":
    build()
