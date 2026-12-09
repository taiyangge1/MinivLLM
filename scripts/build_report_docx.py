#!/usr/bin/env python3
"""Build docs/MiniVLLM项目技术报告.docx from the Markdown source.

Usage:
    uv run --with python-docx python scripts/build_report_docx.py

The Markdown dialect is intentionally small: %T/%S/%A/%D metadata lines,
"# " and "## " headings, pipe tables, **bold** inline, and plain paragraphs.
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
SOURCE = ROOT / "docs" / "MiniVLLM项目技术报告.md"
TARGET = ROOT / "docs" / "MiniVLLM项目技术报告.docx"

BODY_CN = "宋体"
BODY_EN = "Times New Roman"
HEADING_CN = "黑体"
INK = RGBColor(0x1A, 0x1A, 0x1A)
MUTED = RGBColor(0x59, 0x59, 0x59)

COLUMN_WIDTHS = {
    3: [5.0, 5.4, 5.4],
    4: [3.3, 3.5, 4.4, 4.6],
    5: [3.2, 3.0, 3.0, 2.6, 4.0],
}


def set_run_font(run, *, cn=BODY_CN, en=BODY_EN, size=11, bold=None, color=INK):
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


def configure_document(doc):
    section = doc.sections[0]
    section.page_width = Cm(21.0)
    section.page_height = Cm(29.7)
    for attr in ("top_margin", "bottom_margin", "left_margin", "right_margin"):
        setattr(section, attr, Cm(2.54))
    section.header_distance = Cm(1.5)
    section.footer_distance = Cm(1.5)
    section.different_first_page_header_footer = True

    normal = doc.styles["Normal"]
    normal.font.name = BODY_EN
    normal.font.size = Pt(11)
    normal.font.color.rgb = INK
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

    for name, size in (("Heading 1", 15), ("Heading 2", 12)):
        style = doc.styles[name]
        style.font.name = BODY_EN
        style.font.size = Pt(size)
        style.font.bold = True
        style.font.color.rgb = INK
        style.paragraph_format.space_before = Pt(12 if name == "Heading 1" else 8)
        style.paragraph_format.space_after = Pt(6)
        style.paragraph_format.keep_with_next = True

    # Header and footer (pages 2+); title page intentionally clean.
    header = section.header
    hp = header.paragraphs[0]
    hp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
    hr = hp.add_run("MiniVLLM 项目技术报告")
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


def add_paragraph(doc, text, *, first_indent=True):
    p = doc.add_paragraph()
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.ONE_POINT_FIVE
    pf.space_before = Pt(0)
    pf.space_after = Pt(0)
    if first_indent:
        pf.first_line_indent = Pt(22)
    p.alignment = WD_ALIGN_PARAGRAPH.JUSTIFY
    for chunk in re.split(r"(\*\*[^*]+\*\*)", text):
        if not chunk:
            continue
        bold = chunk.startswith("**") and chunk.endswith("**")
        run = p.add_run(chunk[2:-2] if bold else chunk)
        set_run_font(run, bold=bold)
    return p


def add_heading(doc, text, level):
    p = doc.add_paragraph(style=f"Heading {level}")
    pf = p.paragraph_format
    pf.line_spacing_rule = WD_LINE_SPACING.SINGLE
    pf.first_line_indent = None
    run = p.add_run(text)
    set_run_font(run, cn=HEADING_CN, size=15 if level == 1 else 12, bold=True)
    return p


def add_table(doc, rows):
    header, body = rows[0], rows[1:]
    table = doc.add_table(rows=len(rows), cols=len(header))
    table.style = "Table Grid"
    table.alignment = WD_TABLE_ALIGNMENT.CENTER
    table.autofit = False

    widths = COLUMN_WIDTHS.get(len(header))
    if widths:
        for col_idx, width in enumerate(widths):
            table.columns[col_idx].width = Cm(width)
    for row_idx, values in enumerate([header] + body):
        row = table.rows[row_idx]
        tr_pr = row._tr.get_or_add_trPr()
        cant_split = OxmlElement("w:cantSplit")
        tr_pr.append(cant_split)
        for col_idx, value in enumerate(values):
            cell = row.cells[col_idx]
            cell.vertical_alignment = WD_ALIGN_VERTICAL.CENTER
            if widths:
                cell.width = Cm(widths[col_idx])
            paragraph = cell.paragraphs[0]
            paragraph.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
            paragraph.paragraph_format.space_before = Pt(1)
            paragraph.paragraph_format.space_after = Pt(1)
            paragraph.alignment = (
                WD_ALIGN_PARAGRAPH.LEFT if col_idx == 0 else WD_ALIGN_PARAGRAPH.CENTER
            )
            run = paragraph.add_run(value)
            set_run_font(run, size=9, bold=(row_idx == 0))
            if row_idx == 0:
                shade(cell, "E7E6E2")

    # Spacer after the table so the following paragraph is not glued to it.
    spacer = doc.add_paragraph()
    spacer.paragraph_format.space_after = Pt(0)
    spacer.paragraph_format.line_spacing = 0.5
    for run in spacer.runs:
        set_run_font(run, size=4)
    return table


def add_caption(doc, text):
    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.first_line_indent = None
    p.paragraph_format.space_before = Pt(8)
    p.paragraph_format.space_after = Pt(3)
    p.paragraph_format.keep_with_next = True
    run = p.add_run(text)
    set_run_font(run, cn=HEADING_CN, size=9.5, bold=True)
    return p


def add_title_page(doc, meta):
    for _ in range(6):
        doc.add_paragraph()

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(10)
    run = p.add_run(meta.get("title", ""))
    set_run_font(run, cn=HEADING_CN, size=22, bold=True)

    p = doc.add_paragraph()
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    p.paragraph_format.space_after = Pt(90)
    run = p.add_run(meta.get("subtitle", ""))
    set_run_font(run, cn=HEADING_CN, size=14, color=MUTED)

    for key, label in (("author", "作者"), ("date", "日期")):
        p = doc.add_paragraph()
        p.alignment = WD_ALIGN_PARAGRAPH.CENTER
        p.paragraph_format.space_after = Pt(6)
        run = p.add_run(f"{label}：{meta.get(key, '')}")
        set_run_font(run, cn=BODY_CN, size=12)

    doc.add_page_break()


def parse_markdown(path):
    lines = path.read_text(encoding="utf-8").splitlines()
    meta, blocks = {}, []
    i = 0
    paragraph_buffer = []

    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            key, _, value = lines[i].partition(":")
            meta[key.strip()] = value.strip()
            i += 1
        i += 1

    def flush_paragraph():
        if paragraph_buffer:
            blocks.append(("p", "".join(paragraph_buffer).strip()))
            paragraph_buffer.clear()

    while i < len(lines):
        line = lines[i]
        stripped = line.strip()
        if stripped.startswith("%") and len(stripped) > 2 and stripped[2] == " ":
            flush_paragraph()
            meta[stripped[1]] = stripped[3:].strip()
            i += 1
            continue
        if not stripped:
            flush_paragraph()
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
        if stripped.startswith("|"):
            flush_paragraph()
            rows = []
            while i < len(lines) and lines[i].strip().startswith("|"):
                cells = [c.strip() for c in lines[i].strip().strip("|").split("|")]
                if not all(re.fullmatch(r":?-{2,}:?", c) for c in cells):
                    rows.append(cells)
                i += 1
            if rows:
                blocks.append(("table", rows))
            continue
        paragraph_buffer.append(stripped)
        i += 1
    flush_paragraph()
    return meta, blocks


def main():
    meta, blocks = parse_markdown(SOURCE)
    doc = Document()
    configure_document(doc)
    doc.core_properties.title = meta.get("title", "")
    doc.core_properties.author = meta.get("author", "")
    doc.core_properties.subject = meta.get("subtitle", "")

    add_title_page(doc, meta)

    for kind, value in blocks:
        if kind == "h1":
            add_heading(doc, value, 1)
        elif kind == "h2":
            add_heading(doc, value, 2)
        elif kind == "table":
            add_table(doc, value)
        else:
            if value.startswith("表 ") and "|" not in value:
                add_caption(doc, value)
            elif value.startswith("[") and re.match(r"\[\d+\]", value):
                p = doc.add_paragraph()
                p.paragraph_format.line_spacing_rule = WD_LINE_SPACING.SINGLE
                p.paragraph_format.space_after = Pt(3)
                p.paragraph_format.left_indent = Cm(0.74)
                p.paragraph_format.first_line_indent = Cm(-0.74)
                run = p.add_run(value)
                set_run_font(run, size=9)
            else:
                add_paragraph(doc, value)

    doc.save(TARGET)
    print(f"wrote {TARGET} ({TARGET.stat().st_size} bytes)")


if __name__ == "__main__":
    main()
