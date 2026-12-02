"""Shared python-docx styling that mirrors the DEPI 'Deliverable Template v1.0' look."""
from __future__ import annotations

from pathlib import Path

from docx import Document
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

NAVY = RGBColor(0x1F, 0x38, 0x64)
GREY = RGBColor(0x6B, 0x72, 0x80)
HEADER_FILL = "E8EDF5"
BOX_FILL = "F2F4F8"

TEAM = "Traffic Vision Team (NHA-5-170)"
TITLE = "Traffic Sign Recognition System Using Deep Learning"
REPO = "https://github.com/nhahub/NHA-5-170"


def _shade(cell, fill: str) -> None:
    tcPr = cell._tc.get_or_add_tcPr()
    shd = OxmlElement("w:shd")
    shd.set(qn("w:val"), "clear"); shd.set(qn("w:color"), "auto"); shd.set(qn("w:fill"), fill)
    tcPr.append(shd)


def _bottom_border(paragraph, color="C7D2E3") -> None:
    pPr = paragraph._p.get_or_add_pPr()
    bdr = OxmlElement("w:pBdr")
    b = OxmlElement("w:bottom")
    b.set(qn("w:val"), "single"); b.set(qn("w:sz"), "6"); b.set(qn("w:space"), "1"); b.set(qn("w:color"), color)
    bdr.append(b); pPr.append(bdr)


def _page_field(run) -> None:
    for kind, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if kind:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), kind)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        run._r.append(el)


class Doc:
    def __init__(self, stage_label: str, date: str, version: str = "v1", team: str = TEAM):
        self.d = Document()
        self.stage_label = stage_label
        sec = self.d.sections[0]
        sec.page_width, sec.page_height = Cm(21.59), Cm(27.94)
        sec.left_margin = sec.right_margin = Cm(2.0)
        sec.top_margin = sec.bottom_margin = Cm(1.8)
        st = self.d.styles["Normal"]
        st.font.name = "Calibri"; st.font.size = Pt(10)
        st.element.rPr.rFonts.set(qn("w:eastAsia"), "Calibri")
        st.paragraph_format.space_after = Pt(4)
        # footer
        fp = sec.footer.paragraphs[0]
        fp.alignment = WD_ALIGN_PARAGRAPH.RIGHT
        r = fp.add_run(f"{stage_label}  |  Page "); r.font.size = Pt(8); r.font.color.rgb = GREY
        r2 = fp.add_run(); r2.font.size = Pt(8); r2.font.color.rgb = GREY; _page_field(r2)
        # title block
        p = self.d.add_paragraph(); run = p.add_run(stage_label)
        run.bold = True; run.font.size = Pt(20); run.font.color.rgb = NAVY
        p = self.d.add_paragraph(); run = p.add_run("ML Diploma Graduation Project  |  Deliverable Template v1.0")
        run.font.size = Pt(10.5); run.font.color.rgb = GREY
        self.kv([("Team name", team), ("Project title", TITLE), ("Submission date", date), ("Version", version)])

    # ------------------------------------------------------------------ blocks
    def h(self, text: str) -> None:
        p = self.d.add_paragraph()
        p.paragraph_format.space_before = Pt(14); p.paragraph_format.space_after = Pt(6)
        r = p.add_run(text); r.bold = True; r.font.size = Pt(13); r.font.color.rgb = NAVY
        _bottom_border(p)

    def h2(self, text: str) -> None:
        p = self.d.add_paragraph(); p.paragraph_format.space_before = Pt(8)
        r = p.add_run(text); r.bold = True; r.font.size = Pt(11); r.font.color.rgb = NAVY

    def p(self, text: str, bold_prefix: str | None = None, size: float = 10) -> None:
        para = self.d.add_paragraph()
        if bold_prefix:
            r = para.add_run(bold_prefix); r.bold = True; r.font.size = Pt(size)
        r = para.add_run(text); r.font.size = Pt(size)

    def box(self, text: str) -> None:
        """Shaded paragraph box (the template's answer area)."""
        t = self.d.add_table(rows=1, cols=1); t.alignment = WD_TABLE_ALIGNMENT.CENTER
        c = t.cell(0, 0); _shade(c, BOX_FILL)
        paras = text.strip().split("\n")
        c.paragraphs[0].text = paras[0]
        for line in paras[1:]:
            c.add_paragraph(line)
        for para in c.paragraphs:
            for r in para.runs:
                r.font.size = Pt(9.5)
        self.d.add_paragraph()

    def bullets(self, items: list[str], style: str = "List Bullet") -> None:
        for it in items:
            para = self.d.add_paragraph(style=style)
            if "::" in it:
                head, tail = it.split("::", 1)
                r = para.add_run(head + ":"); r.bold = True
                para.add_run(tail)
            else:
                para.add_run(it)
            para.paragraph_format.space_after = Pt(2)

    def kv(self, rows: list[tuple[str, str]], widths=(4.5, 13.0)) -> None:
        t = self.d.add_table(rows=0, cols=2); t.style = "Table Grid"
        for k, v in rows:
            cells = t.add_row().cells
            cells[0].text, cells[1].text = k, str(v)
            _shade(cells[0], HEADER_FILL)
            cells[0].paragraphs[0].runs[0].bold = True
            for c, w in zip(cells, widths):
                c.width = Cm(w)
                for r in c.paragraphs[0].runs:
                    r.font.size = Pt(9.5)
        self.d.add_paragraph()

    def table(self, headers: list[str], rows: list[list], widths: list[float] | None = None, size: float = 8.5) -> None:
        t = self.d.add_table(rows=1, cols=len(headers)); t.style = "Table Grid"
        t.alignment = WD_TABLE_ALIGNMENT.CENTER
        for i, h in enumerate(headers):
            c = t.rows[0].cells[i]; c.text = h; _shade(c, HEADER_FILL)
            r = c.paragraphs[0].runs[0]; r.bold = True; r.font.size = Pt(size + 0.5); r.font.color.rgb = NAVY
        for row in rows:
            cells = t.add_row().cells
            for i, v in enumerate(row):
                cells[i].text = str(v)
                for r in cells[i].paragraphs[0].runs:
                    r.font.size = Pt(size)
        if widths:
            for row in t.rows:
                for c, w in zip(row.cells, widths):
                    c.width = Cm(w)
        self.d.add_paragraph()

    def image(self, path: Path, width_cm: float = 16.5, caption: str | None = None) -> None:
        if not Path(path).exists():
            self.p(f"[figure missing: {Path(path).name}]")
            return
        self.d.add_picture(str(path), width=Cm(width_cm))
        self.d.paragraphs[-1].alignment = WD_ALIGN_PARAGRAPH.CENTER
        if caption:
            para = self.d.add_paragraph(); para.alignment = WD_ALIGN_PARAGRAPH.CENTER
            r = para.add_run(caption); r.italic = True; r.font.size = Pt(8.5); r.font.color.rgb = GREY

    def checklist(self, items: list[str]) -> None:
        self.h("Before you submit, check that")
        for it in items:
            para = self.d.add_paragraph(); r = para.add_run("☑  " + it); r.font.size = Pt(10)

    def page_break(self) -> None:
        self.d.add_page_break()

    def save(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        self.d.save(path)
