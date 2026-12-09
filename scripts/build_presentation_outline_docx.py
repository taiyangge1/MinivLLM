#!/usr/bin/env python3
"""Build docs/presentation/长图文小显存优化_Pre大纲.docx from Markdown.

Usage:
    uv run --with python-docx --with pillow python scripts/build_presentation_outline_docx.py

Markdown dialect:
  - YAML front matter (title/subtitle/author/date)
  - "# ", "## ", "### " headings
  - pipe tables; optional "<!-- widths: 1,2,3 -->" before a table
  - "> " callout blocks (consecutive lines)
  - "!image path | caption | width_cm"
  - "- " bullets, "1. " numbered items
  - "```" fenced code blocks
  - "<!-- pagebreak -->"
  - inline **bold** and `code`
"""

from __future__ import annotations

import re
from pathlib import Path

from docx import Document
from docx.enum.table import WD_ALIGN_VERTICAL, WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_LINE_SPACING
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
SOURCE = ROOT / "docs" / "presentation" / "长图文小显存优化_Pre大纲.md"
TARGET = ROOT / "docs" / "presentation" / "长图文小显存优化_Pre大纲.docx"

BODY_CN = "宋体"
BODY_EN = "Times New Roman"
HEADING_CN = "黑体"
CODE_EN = "Consolas"
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x59, 0x59, 0x59)
NAVY = RGBColor(0x1F, 0x38, 0x64)
RED = RGBColor(0xC0, 0x00, 0x00)
TABLE_HEADER_FILL = "E8EEF7"
CALLOUT_FILL = "FDF2F2"
CODE_FILL = "F5F5F5"
TEXT_WIDTH_CM = 16.6

GENERIC_WIDTHS = {
    1: [16.6],
    2: [5.0, 11.6],
    3: [4.8, 5.6, 6.2],
    4: [4.0, 4.2, 4.2, 4.2],
    5: [3.4, 3.2, 3.2, 3.2, 3.6],
    6: [3.0, 2.7, 2.7, 2.7, 2.7, 2.8],
    7: [2.6, 2.4, 2.3, 2.3, 2.3, 2.3, 2.4],
    8: [2.2, 2.1, 2.0, 2.0, 2.0, 2.0, 2.0, 2.3],
}


# ---------------------------------------------------------------------------
# Low-level helpers
# ---------------------------------------------------------------------------


def set_run_font(run, *, cn=BODY_CN, en=BODY_EN, size=10.5, bold=None, color=INK):
    run.font.name = en
    run.font.size = Pt(size)
    if bold is not None:
        run.font.bold = bold
    run.font.color.rgb = color
    rpr = run._element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), en)
    rfonts.set(qn("w:hAnsi"), en)
    rfonts.set(qn("w:eastAsia"), cn)
    rfonts.set(qn("w:cs"), en)


def shade(cell, hex_fill):
    tc_pr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), hex_fill)
    tc_pr.append(shd)


def set_cell_margins(cell, top=40, start=70, bottom=40, end=70):
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_mar = tc_pr.find(qn("w:tcMar"))
    if tc_mar is None:
        tc_mar = OxmlElement("w:tcMar")
        tc_pr.append(tc_mar)
    for tag, value in (("w:top", top), ("w:start", start), ("w:bottom", bottom), ("w:end", end)):
        node = tc_mar.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            tc_mar.append(node)
        node.set(qn("w:w"), str(value))
        node.set(qn("w:type"), "dxa")


def set_cell_border(cell, **kwargs):
    """Set cell borders. kwargs: top/left/bottom/right = (sz, color) or None."""
    tc_pr = cell._tc.get_or_add_tcPr()
    tc_borders = tc_pr.find(qn("w:tcBorders"))
    if tc_borders is None:
        tc_borders = OxmlElement("w:tcBorders")
        tc_pr.append(tc_borders)
    for edge in ("top", "left", "bottom", "right"):
        if edge not in kwargs:
            continue
        value = kwargs[edge]
        tag = f"w:{edge}"
        node = tc_borders.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            tc_borders.append(node)
        if value is None:
            node.set(qn("w:val"), "nil")
        else:
            sz, color = value
            node.set(qn("w:val"), "single")
            node.set(qn("w:sz"), str(sz))
            node.set(qn("w:space"), "0")
            node.set(qn("w:color"), color)


def set_table_borders(table, color="BFBFBF", sz=4):
    tbl_pr = table._tbl.tblPr
    tbl_borders = tbl_pr.find(qn("w:tblBorders"))
    if tbl_borders is None:
        tbl_borders = OxmlElement("w:tblBorders")
        tbl_pr.append(tbl_borders)
    for edge in ("top", "left", "bottom", "right", "insideH", "insideV"):
        tag = f"w:{edge}"
        node = tbl_borders.find(qn(tag))
        if node is None:
            node = OxmlElement(tag)
            tbl_borders.append(node)
        node.set(qn("w:val"), "single")
        node.set(qn("w:sz"), str(sz))
        node.set(qn("w:space"), "0")
        node.set(qn("w:color"), color)


def add_field(paragraph, instruction, placeholder="1"):
    run = paragraph.add_run()
    fld_begin = OxmlElement("w:fldChar")
    fld_begin.set(qn("w:fldCharType"), "begin")
    run._r.append(fld_begin)

    instr = OxmlElement("w:instrText")
    instr.set(qn("xml:space"), "preserve")
    instr.text = f" {instruction} "
    run._r.append(instr)

    fld_sep = OxmlElement("w:fldChar")
    fld_sep.set(qn("w:fldCharType"), "separate")
    run._r.append(fld_sep)

    text = OxmlElement("w:t")
    text.text = placeholder
    run._r.append(text)

    fld_end = OxmlElement("w:fldChar")
    fld_end.set(qn("w:fldCharType"), "end")
    run._r.append(fld_end)


def add_bottom_border(paragraph, color="2E5C8A", sz=8, space=4):
    p_pr = paragraph._p.get_or_add_pPr()
    p_bdr = p_pr.find(qn("w:pBdr"))
    if p_bdr is None:
        p_bdr = OxmlElement("w:pBdr")
        p_pr.append(p_bdr)
    bottom = OxmlElement("w:bottom")
    bottom.set(qn("w:val"), "single")
    bottom.set(qn("w:sz"), str(sz))
    bottom.set(qn("w:space"), str(space))
    bottom.set(qn("w:color"), color)
    p_bdr.append(bottom)


def normalize_widths(widths):
    if not widths:
        return None
    total = sum(widths)
    if total <= 0:
        return None
    return [w * TEXT_WIDTH_CM / total for w in widths]


# ---------------------------------------------------------------------------
# Document setup
# ---------------------------------------------------------------------------


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, attr, Cm(2.2))
    section.header_distance = Cm(1.3)
    section.footer_distance = Cm(1.3)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = BODY_EN
    normal.font.size = Pt(10.5)
    normal.font.color.rgb = INK
    normal.paragraph_format.line_spacing = 1.3
    normal.paragraph_format.space_after = Pt(4)
    normal.paragraph_format.space_before = Pt(0)
    rpr = normal.element.get_or_add_rPr()
    rfonts = rpr.find(qn("w:rFonts"))
    if rfonts is None:
        rfonts = OxmlElement("w:rFonts")
        rpr.append(rfonts)
    rfonts.set(qn("w:ascii"), BODY_EN)
    rfonts.set(qn("w:hAnsi"), BODY_EN)
    rfonts.set(qn("w:eastAsia"), BODY_CN)

    lang = OxmlElement("w:lang")
    lang.set(qn("w:val"), "en-US")
    lang.set(qn("w:eastAsia"), "zh-CN")
    rpr.append(lang)

    for name, size in (("Heading 1", 16), ("Heading 2", 13), ("Heading 3", 11.5)):
        style = doc.styles[name]
        style.font.name = BODY_EN
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = NAVY if name != "Heading 3" else INK
        style.paragraph_format.space_before = Pt(18 if name == "Heading 1" else 12 if name == "Heading 2" else 9)
        style.paragraph_format.space_after = Pt(7 if name == "Heading 1" else 5 if name == "Heading 2" else 3)
        style.paragraph_format.keep_with_next = True

    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("CIE6053 Final Project · 长图文小显存优化 Pre 大纲")
    set_run_font(hr, size=9, color=MUTED)

    footer = section.footer
    fp = footer.paragraphs[0]
    fp.alignment = WD_ALIGN_PARAGRAPH.CENTER
    r1 = fp.add_run("第 ")
    set_run_font(r1, size=9, color=MUTED)
    add_field(fp, "PAGE")
    for run in fp.runs:
        set_run_font(run, size=9, color=MUTED)
    r2 = fp.add_run(" 页")
    set_run_font(r2, size=9, color=MUTED)


# ---------------------------------------------------------------------------
# Inline formatting
# ---------------------------------------------------------------------------


INLINE_PATTERN = re.compile(r"(\*\*.+?\*\*|`[^`]+`)")


def add_runs(paragraph, text, *, size=10.5, bold_default=False, color=INK):
    for chunk in INLINE_PATTERN.split(text):
        if not chunk:
            continue
        if chunk.startswith("**") and chunk.endswith("**") and len(chunk) > 4:
            run = paragraph.add_run(chunk[2:-2])
            set_run_font(run, size=size, bold=True, color=color)
        elif chunk.startswith("`") and chunk.endswith("`") and len(chunk) > 2:
            run = paragraph.add_run(chunk[1:-1])
            set_run_font(run, cn=BODY_CN, en=CODE_EN, size=max(size - 0.8, 8), bold=bold_default, color=RGBColor(0x2F, 0x2F, 0x2F))
        else:
            run = paragraph.add_run(chunk)
            set_run_font(run, size=size, bold=bold_default, color=color)


# ---------------------------------------------------------------------------
# Block builders
# ---------------------------------------------------------------------------


def add_heading(doc, text, level):
    p = doc.add_paragraph(style=f"Heading {level}")
    pf = p.paragraph_format
    pf.line_spacing = 1.0
    pf.first_line_indent = None
    run = p.add_run(text)
    if level == 1:
        set_run_font(run, cn=HEADING_CN, size=16, bold=True, color=NAVY)
        add_bottom_border(p)
    elif level == 2:
        set_run_font(run, cn=HEADING_CN, size=13, bold=True, color=NAVY)
    else:
        set_run_font(run, cn=HEADING_CN, size=11.5, bold=True, color=INK)
    return p


def add_paragraph(doc, text, *, indent=True):
    bold_only = bool(re.match(r"^\*\*[^*]+\*\*[：: ]*$", text.strip()))
    if bold_only:
        indent = False
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.35
    pf.space_before = Pt(6) if bold_only else Pt(0)
    pf.space_after = Pt(3) if bold_only else Pt(4)
    pf.first_line_indent = Cm(0.74) if indent else None
    if bold_only:
        pf.keep_with_next = True
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    add_runs(p, text, size=10.5)
    return p


def add_bullet(doc, text, *, level=0):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.3
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    pf.left_indent = Cm(0.55 + 0.55 * level)
    pf.first_line_indent = Cm(-0.35)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    bullet = p.add_run("• ")
    set_run_font(bullet, size=10.5, bold=True, color=NAVY)
    add_runs(p, text, size=10.5)
    return p


def add_checkbox(doc, text, checked=False):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.3
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    pf.left_indent = Cm(0.7)
    pf.first_line_indent = Cm(-0.45)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    mark = p.add_run("☑ " if checked else "☐ ")
    set_run_font(mark, size=10.5, bold=True, color=NAVY)
    add_runs(p, text, size=10.5)
    return p


def add_numbered(doc, number, text):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing = 1.3
    pf.space_before = Pt(0)
    pf.space_after = Pt(2)
    pf.left_indent = Cm(0.7)
    pf.first_line_indent = Cm(-0.45)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    prefix = p.add_run(f"{number}. ")
    set_run_font(prefix, size=10.5, bold=True, color=NAVY)
    add_runs(p, text, size=10.5)
    return p


def add_callout(doc, lines):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(TEXT_WIDTH_CM)
    cell = table.rows[0].cells[0]
    cell.width = Cm(TEXT_WIDTH_CM)
    shade(cell, CALLOUT_FILL)
    set_cell_margins(cell, top=100, start=160, bottom=100, end=160)
    set_cell_border(cell, left=(18, "C00000"), top=None, bottom=None, right=None)

    first = True
    for raw in lines:
        text = raw.strip()
        if not text:
            continue
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        pf = p.paragraph_format
        pf.line_spacing = 1.3
        pf.space_before = Pt(0)
        pf.space_after = Pt(2)
        pf.first_line_indent = None
        p.alignment = WD_ALIGN_PARAGRAPH.LEFT
        if text.startswith("- "):
            bullet = p.add_run("• ")
            set_run_font(bullet, size=10, bold=True, color=RED)
            add_runs(p, text[2:], size=10, color=INK)
        elif re.match(r"^\d+\.\s+", text):
            prefix, rest = text.split(" ", 1)
            run = p.add_run(prefix + " ")
            set_run_font(run, size=10, bold=True, color=RED)
            add_runs(p, rest, size=10, color=INK)
        else:
            add_runs(p, text, size=10, color=INK)

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 0.6
    return table


def add_table(doc, rows, widths=None):
    if not rows:
        return None
    header, body = rows[0], rows[1:]
    ncols = len(header)
    col_widths = normalize_widths(widths) if widths and len(widths) == ncols else GENERIC_WIDTHS.get(ncols)
    if col_widths is None:
        col_widths = [TEXT_WIDTH_CM / ncols] * ncols

    table = doc.add_table(rows=len(rows), cols=ncols)
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    set_table_borders(table, color="BFBFBF", sz=4)

    for idx, width in enumerate(col_widths):
        table.columns[idx].width = Cm(width)

    keep_together = len(rows) <= 10
    for row_idx, values in enumerate([header] + body):
        row = table.rows[row_idx]
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        if row_idx == 0:
            tbl_header = OxmlElement("w:tblHeader")
            tr_pr.append(tbl_header)

        for col_idx in range(ncols):
            value = values[col_idx] if col_idx < len(values) else ""
            cell = row.cells[col_idx]
            cell.width = Cm(col_widths[col_idx])
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            set_cell_margins(cell, top=30, start=60, bottom=30, end=60)
            p = cell.paragraphs[0]
            pf = p.paragraph_format
            pf.line_spacing = 1.1
            pf.space_before = Pt(0)
            pf.space_after = Pt(0)
            pf.first_line_indent = None
            p.alignment = WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            add_runs(p, value, size=9, bold_default=(row_idx == 0), color=INK)
            if row_idx == 0:
                shade(cell, TABLE_HEADER_FILL)
            if keep_together and row_idx < len(rows) - 1:
                pf.keep_with_next = True

    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 0.6
    return table


def add_image(doc, path, caption, width_cm):
    image_path = Path(path)
    if not image_path.is_absolute():
        image_path = ROOT / image_path
    if not image_path.exists():
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        run = p.add_run(f"[缺图：{image_path}]")
        set_run_font(run, size=9, color=RED)
        return
    doc.add_picture(str(image_path), width=Cm(width_cm))
    pic_p = doc.paragraphs[-1]
    pic_p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    pic_p.paragraph_format.space_before = Pt(4)
    pic_p.paragraph_format.space_after = Pt(2)
    if caption:
        cap = doc.add_paragraph()
        cap.alignment = WD_ALIGN_PARAGRAPH.CENTER
        cap.paragraph_format.space_before = Pt(0)
        cap.paragraph_format.space_after = Pt(8)
        run = cap.add_run(caption)
        set_run_font(run, cn=HEADING_CN, size=9, color=MUTED)


def add_code_block(doc, lines):
    table = doc.add_table(rows=1, cols=1)
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False
    table.columns[0].width = Cm(TEXT_WIDTH_CM)
    cell = table.rows[0].cells[0]
    cell.width = Cm(TEXT_WIDTH_CM)
    shade(cell, CODE_FILL)
    set_cell_margins(cell, top=80, start=140, bottom=80, end=140)
    set_cell_border(cell, left=(12, "BFBFBF"), top=None, bottom=None, right=None)
    first = True
    for line in lines:
        p = cell.paragraphs[0] if first else cell.add_paragraph()
        first = False
        p.paragraph_format.line_spacing = 1.0
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.first_line_indent = None
        run = p.add_run(line)
        set_run_font(run, cn=BODY_CN, en=CODE_EN, size=9, color=RGBColor(0x2F, 0x2F, 0x2F))
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 0.6


# ---------------------------------------------------------------------------
# Cover
# ---------------------------------------------------------------------------


def add_cover(doc, cover_blocks):
    title = ""
    subtitle = ""
    info_lines = []
    callout_lines = []

    i = 0
    while i < len(cover_blocks):
        kind, value = cover_blocks[i]
        if kind == "h2" and not title:
            title = value
        elif kind == "p" and not subtitle and value.startswith("**"):
            subtitle = value.strip("*").strip()
        elif kind == "p":
            info_lines.append(value)
        elif kind == "callout":
            callout_lines.append(value)
        i += 1

    for _ in range(5):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run(title)
    set_run_font(run, cn=HEADING_CN, size=26, bold=True, color=NAVY)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    run = p.add_run(subtitle)
    set_run_font(run, cn=BODY_CN, size=12, color=MUTED)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(18)
    add_bottom_border(p, color="C00000", sz=10, space=2)

    for line in info_lines:
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(4)
        add_runs(p, line, size=11, color=INK)

    doc.add_paragraph()
    for lines in callout_lines:
        add_callout(doc, lines)

    doc.add_page_break()


# ---------------------------------------------------------------------------
# Parser
# ---------------------------------------------------------------------------


def parse_markdown(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    meta = {}
    blocks = []
    i = 0

    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            key, _, value = lines[i].partition(":")
            meta[key.strip()] = value.strip()
            i += 1
        i += 1

    paragraph_buffer = []
    pending_widths = None

    def flush_paragraph():
        if paragraph_buffer:
            blocks.append(("p", "".join(paragraph_buffer).strip()))
            paragraph_buffer.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()

        if not stripped:
            flush_paragraph()
            i += 1
            continue

        if stripped == "<!-- pagebreak -->":
            flush_paragraph()
            blocks.append(("pagebreak", ""))
            i += 1
            continue

        width_match = re.match(r"<!--\s*widths:\s*([\d.,\s]+)\s*-->", stripped)
        if width_match:
            flush_paragraph()
            pending_widths = [float(x) for x in width_match.group(1).split(",") if x.strip()]
            i += 1
            continue

        if stripped.startswith("!image "):
            flush_paragraph()
            parts = [p.strip() for p in stripped[len("!image "):].split("|")]
            image_path = parts[0]
            caption = parts[1] if len(parts) > 1 else ""
            width = float(parts[2]) if len(parts) > 2 else 16.0
            blocks.append(("image", (image_path, caption, width)))
            i += 1
            continue

        if stripped.startswith("```"):
            flush_paragraph()
            i += 1
            code_lines = []
            while i < len(lines) and not lines[i].strip().startswith("```"):
                code_lines.append(lines[i])
                i += 1
            i += 1
            blocks.append(("code", code_lines))
            continue

        if stripped.startswith("### "):
            flush_paragraph()
            blocks.append(("h3", stripped[4:].strip()))
            i += 1
            continue

        if stripped.startswith("## "):
            flush_paragraph()
            blocks.append(("h2", stripped[3:].strip()))
            i += 1
            continue

        if stripped.startswith("# "):
            flush_paragraph()
            blocks.append(("h1", stripped[2:].strip()))
            i += 1
            continue

        if stripped.startswith(">"):
            flush_paragraph()
            callout = []
            while i < len(lines) and lines[i].strip().startswith(">"):
                text = lines[i].strip()
                text = text[1:].lstrip()
                callout.append(text)
                i += 1
            blocks.append(("callout", callout))
            continue

        if stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                blocks.append(("table", (rows, pending_widths)))
                pending_widths = None
            continue

        if stripped.startswith("- [ ] "):
            flush_paragraph()
            blocks.append(("checkbox", (stripped[6:].strip(), False)))
            i += 1
            continue

        if stripped.startswith("- [x] ") or stripped.startswith("- [X] "):
            flush_paragraph()
            blocks.append(("checkbox", (stripped[6:].strip(), True)))
            i += 1
            continue

        if stripped.startswith("- "):
            flush_paragraph()
            level = (len(line) - len(line.lstrip())) // 2
            blocks.append(("bullet", (stripped[2:].strip(), level)))
            i += 1
            continue

        number_match = re.match(r"^(\d+)\.\s+(.*)$", stripped)
        if number_match:
            flush_paragraph()
            blocks.append(("number", (number_match.group(1), number_match.group(2))))
            i += 1
            continue

        paragraph_buffer.append(stripped)
        i += 1

    flush_paragraph()
    return meta, blocks


# ---------------------------------------------------------------------------
# Main
# ---------------------------------------------------------------------------


def main():
    meta, blocks = parse_markdown(SOURCE)
    doc = Document()
    configure_document(doc)
    doc.core_properties.title = meta.get("title", "小显存上的长图文推理")
    doc.core_properties.subject = meta.get("subtitle", "")
    doc.core_properties.author = meta.get("author", "")

    # Cover: consume the "封面" H1 and everything up to the first pagebreak.
    cover_blocks = []
    if blocks and blocks[0] == ("h1", "封面"):
        blocks = blocks[1:]
        while blocks and blocks[0][0] != "pagebreak":
            cover_blocks.append(blocks.pop(0))
        if blocks and blocks[0][0] == "pagebreak":
            blocks.pop(0)
    add_cover(doc, cover_blocks)

    for kind, value in blocks:
        if kind == "h1":
            add_heading(doc, value, 1)
        elif kind == "h2":
            add_heading(doc, value, 2)
        elif kind == "h3":
            add_heading(doc, value, 3)
        elif kind == "pagebreak":
            doc.add_page_break()
        elif kind == "image":
            path, caption, width = value
            add_image(doc, path, caption, width)
        elif kind == "table":
            rows, widths = value
            add_table(doc, rows, widths)
        elif kind == "callout":
            add_callout(doc, value)
        elif kind == "bullet":
            text, level = value
            add_bullet(doc, text, level=level)
        elif kind == "number":
            number, text = value
            add_numbered(doc, number, text)
        elif kind == "checkbox":
            text, checked = value
            add_checkbox(doc, text, checked)
        elif kind == "code":
            add_code_block(doc, value)
        else:
            add_paragraph(doc, value)

    doc.save(TARGET)
    print(f"wrote {TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
