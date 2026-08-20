# 将 docs/技术设计/sherpa_onnx-API使用清单.md 转换为 Word 文档
# 依赖：python-docx（已安装于项目 venv）
# 用法：.venv/Scripts/python.exe tools/md2docx_sherpa_api.py

import re
from pathlib import Path

from docx import Document
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

SRC = Path(r"D:\PycharmProjects\speechflow\docs\技术设计\sherpa_onnx-API使用清单.md")
OUT = Path(r"D:\PycharmProjects\speechflow\docs\技术设计\sherpa_onnx-API使用清单.docx")

ACCENT = RGBColor(0x1F, 0x4E, 0x79)      # 深蓝（标题/强调）
CODE_BG = "F2F2F2"                        # 代码块底纹

CN_FONT = "微软雅黑"
MONO_FONT = "Consolas"


def set_run_font(run, name=CN_FONT, size=10.5, bold=False, color=None, mono=False):
    run.font.name = name
    run.font.size = Pt(size)
    run.font.bold = bold
    if color is not None:
        run.font.color.rgb = color
    rPr = run._element.get_or_add_rPr()
    rFonts = rPr.find(qn("w:rFonts"))
    if rFonts is None:
        rFonts = OxmlElement("w:rFonts")
        rPr.append(rFonts)
    rFonts.set(qn("w:ascii"), MONO_FONT if mono else name)
    rFonts.set(qn("w:hAnsi"), MONO_FONT if mono else name)
    rFonts.set(qn("w:eastAsia"), name)


def shade_paragraph(p, fill=CODE_BG):
    pPr = p._p.get_or_add_pPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear")
    shd.set(qn("w:color"), "auto")
    shd.set(qn("w:fill"), fill)
    pPr.append(shd)


def add_code_block(doc, code):
    for line in code.splitlines():
        p = doc.add_paragraph()
        p.paragraph_format.space_before = Pt(0)
        p.paragraph_format.space_after = Pt(0)
        p.paragraph_format.left_indent = Cm(0.3)
        shade_paragraph(p)
        set_run_font(p.add_run(line if line else " "), name=MONO_FONT, size=9, mono=True)


def add_table(doc, header, rows):
    table = doc.add_table(rows=1, cols=len(header))
    table.style = "Table Grid"
    hdr = table.rows[0].cells
    for i, h in enumerate(header):
        hdr[i].text = ""
        set_run_font(hdr[i].paragraphs[0].add_run(h), size=9.5, bold=True,
                     color=RGBColor(0xFF, 0xFF, 0xFF))
        tcPr = hdr[i]._tc.get_or_add_tcPr()
        shd = OxmlElement("w:shd")
        shd.set(qn("w:val"), "clear")
        shd.set(qn("w:color"), "auto")
        shd.set(qn("w:fill"), "1F4E79")
        tcPr.append(shd)
    for row in rows:
        cells = table.add_row().cells
        for i, val in enumerate(row):
            cells[i].text = ""
            set_run_font(cells[i].paragraphs[0].add_run(val), size=9)
    doc.add_paragraph().paragraph_format.space_after = Pt(4)


def strip_inline(text):
    # 行内代码 / 加粗 / 链接 -> 纯文本
    text = re.sub(r"\[([^\]]+)\]\([^)]*\)", r"\1", text)
    text = re.sub(r"`([^`]*)`", r"\1", text)
    text = re.sub(r"\*\*([^*]+)\*\*", r"\1", text)
    text = re.sub(r"\*([^*]+)\*", r"\1", text)
    return text


def main():
    doc = Document()
    for section in doc.sections:
        section.top_margin = Cm(2.2)
        section.bottom_margin = Cm(2.2)
        section.left_margin = Cm(2.5)
        section.right_margin = Cm(2.5)

    style = doc.styles["Normal"]
    style.font.name = CN_FONT
    style.font.size = Pt(10.5)
    style._element.rPr.rFonts.set(qn("w:eastAsia"), CN_FONT)

    lines = SRC.read_text(encoding="utf-8").splitlines()

    # 跳过 frontmatter
    i = 0
    if lines and lines[0].strip() == "---":
        i = 1
        while i < len(lines) and lines[i].strip() != "---":
            i += 1
        i += 1

    first_h1 = True
    in_code = False
    code_buf = []
    table_buf = []

    def flush_code():
        nonlocal code_buf
        if code_buf:
            add_code_block(doc, "\n".join(code_buf))
            code_buf = []

    def flush_table():
        nonlocal table_buf
        if table_buf:
            rows = [re.split(r"\s*\|\s*", r.strip().strip("|")) for r in table_buf]
            rows = [[c.strip() for c in r] for r in rows]
            header = [strip_inline(c) for c in rows[0]]
            body = [[strip_inline(c) for c in r] for r in rows[1:] if r != [""]]
            add_table(doc, header, body)
            table_buf = []

    while i < len(lines):
        raw = lines[i]
        line = raw.rstrip()
        stripped = line.strip()

        if stripped.startswith("```"):
            if in_code:
                in_code = False
                flush_code()
            else:
                flush_table()
                in_code = True
            i += 1
            continue

        if in_code:
            code_buf.append(line)
            i += 1
            continue

        if re.match(r"^\s*\|", stripped):
            flush_code()
            if re.match(r"^[\s|:-]+$", stripped) and "-" in stripped:
                i += 1
                continue
            table_buf.append(stripped)
            i += 1
            continue
        else:
            flush_table()

        if stripped.startswith("---") or stripped.startswith(">"):
            i += 1
            continue

        if stripped.startswith("# "):
            flush_code()
            if first_h1:
                first_h1 = False
                p = doc.add_paragraph()
                p.alignment = WD_ALIGN_PARAGRAPH.CENTER
                set_run_font(p.add_run(strip_inline(stripped[2:])), size=20, bold=True,
                             color=ACCENT)
                p.paragraph_format.space_after = Pt(10)
            i += 1
            continue

        m = re.match(r"^(#{2,6})\s+(.*)$", stripped)
        if m:
            flush_code()
            level = len(m.group(1))
            text = strip_inline(m.group(2))
            p = doc.add_paragraph()
            size = {2: 15, 3: 12.5, 4: 11.5}.get(level, 11)
            set_run_font(p.add_run(text), size=size, bold=True, color=ACCENT)
            p.paragraph_format.space_before = Pt(10 if level == 2 else 6)
            p.paragraph_format.space_after = Pt(4)
            if level == 2:
                pPr = p._p.get_or_add_pPr()
                pbdr = OxmlElement("w:pBdr")
                bottom = OxmlElement("w:bottom")
                bottom.set(qn("w:val"), "single")
                bottom.set(qn("w:sz"), "6")
                bottom.set(qn("w:space"), "2")
                bottom.set(qn("w:color"), "1F4E79")
                pbdr.append(bottom)
                pPr.append(pbdr)
            i += 1
            continue

        m = re.match(r"^(\s*)[-*+]\s+(.*)$", stripped)
        if m:
            flush_code()
            indent = len(m.group(1)) // 2
            text = strip_inline(m.group(2))
            p = doc.add_paragraph()
            bullet_char = "•" if indent == 0 else "◦"
            prefix = "    " * indent
            p.paragraph_format.left_indent = Cm(0.5 + 0.5 * indent)
            p.paragraph_format.space_after = Pt(2)
            if text.startswith("`") and "`" in text[1:]:
                mcode = re.match(r"^`([^`]*)`\s*(.*)$", text)
                if mcode:
                    set_run_font(p.add_run(prefix + bullet_char + " "), size=10.5)
                    set_run_font(p.add_run(mcode.group(1)), name=MONO_FONT, size=9.5,
                                 mono=True)
                    set_run_font(p.add_run(" " + mcode.group(2)), size=10.5)
                    i += 1
                    continue
            set_run_font(p.add_run(prefix + bullet_char + " " + text), size=10.5)
            i += 1
            continue

        if stripped:
            flush_code()
            p = doc.add_paragraph()
            text = strip_inline(stripped)
            p.paragraph_format.space_after = Pt(4)
            set_run_font(p.add_run(text), size=10.5)
        i += 1

    flush_code()
    flush_table()

    OUT.parent.mkdir(parents=True, exist_ok=True)
    doc.save(OUT)
    print(f"OK -> {OUT}")


if __name__ == "__main__":
    main()
