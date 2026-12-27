"""Susun manuskrip Word (format Automation in Construction) dari paper/manuscript.md.

    python paper/make_figures.py   # sekali, membuat paper/figures/
    python paper/build_docx.py

Hasil: paper/manuscript_AiC.docx dan paper/highlights_AiC.docx
Versi bahasa Indonesia (dari paper/manuscript_id.md):
    python paper/build_docx.py id      -> paper/manuscript_id.docx
Format: Times New Roman 12 pt, spasi ganda, nomor baris berlanjut, nomor halaman,
gambar dan tabel di dalam teks dekat rujukan pertamanya.
"""
import re
from pathlib import Path

import pandas as pd
from docx import Document
from docx.enum.section import WD_SECTION
from docx.enum.table import WD_TABLE_ALIGNMENT
from docx.enum.text import WD_ALIGN_PARAGRAPH, WD_BREAK
from docx.oxml import OxmlElement
from docx.oxml.ns import qn
from docx.shared import Cm, Pt, RGBColor

ROOT = Path(__file__).resolve().parents[1]
PAPER = ROOT / "paper"
MD = PAPER / "manuscript.md"
REFS = PAPER / "references.json"   # kunci -> teks referensi terverifikasi (Crossref/arXiv/DataCite)
OUT = PAPER / "manuscript_AiC.docx"
FONT = "Times New Roman"
LANG = "en"
TXT = {
    "en": {"authors": ("Aris Haris Rismayanaᵃ,*, Ari Sudrajatᵃ, Ade Yulianaᵃ, Novita Lestari Anggreiniᵃ", "ᵃ Politeknik TEDC Bandung, Jl. Politeknik–Pesantren Km 2, Cibabat, Cimahi Utara, Cimahi 40513, Indonesia",
                       "* Corresponding author. E-mail: rismayana@poltektedc.ac.id"),
           "break": ("1. Introduction", "References"),
           "t5": "Table 5. Per-class IoU on the DACL10k test split (mean of three seeds, default thresholds). Best per row in bold.",
           "class": "Class", "object": " (object)", "mean": "mIoU (mean)", "dec": "."},
    "id": {"authors": ("Aris Haris Rismayanaᵃ,*, Ari Sudrajatᵃ, Ade Yulianaᵃ, Novita Lestari Anggreiniᵃ", "ᵃ Politeknik TEDC Bandung, Jl. Politeknik–Pesantren Km 2, Cibabat, Cimahi Utara, Cimahi 40513, Indonesia",
                       "* Penulis korespondensi. Surel: rismayana@poltektedc.ac.id"),
           "break": ("1. Pendahuluan", "Daftar pustaka"),
           "t5": "Tabel 5. IoU per kelas pada pembagian uji DACL10k (rata-rata tiga seed, ambang bawaan). Nilai terbaik per baris dicetak tebal.",
           "class": "Kelas", "object": " (objek)", "mean": "mIoU (rata-rata)", "dec": ","},
}
FIG_WIDTH = {"fig1": 16.5, "fig2": 16.5, "fig3": 15.0, "fig4": 16.5, "fig5": 16.5, "fig6": 13.0,
             "fig7": 16.5, "fig8": 9.0}


# ───────────── gaya dasar ─────────────
def setup(doc):
    sec = doc.sections[0]
    sec.page_width, sec.page_height = Cm(21.0), Cm(29.7)
    for side in ("left_margin", "right_margin", "top_margin", "bottom_margin"):
        setattr(sec, side, Cm(2.5))
    st = doc.styles["Normal"]
    st.font.name, st.font.size = FONT, Pt(12)
    st.element.rPr.rFonts.set(qn("w:eastAsia"), FONT)
    pf = st.paragraph_format
    pf.line_spacing, pf.space_after, pf.space_before = 2.0, Pt(0), Pt(0)
    for name, size in (("Title", 16), ("Heading 1", 13), ("Heading 2", 12), ("Heading 3", 12)):
        h = doc.styles[name]
        h.font.name, h.font.size, h.font.bold = FONT, Pt(size), True
        h.font.italic = name == "Heading 3"
        h.font.color.rgb = RGBColor(0, 0, 0)
        rpr = h.element.get_or_add_rPr()
        rf = rpr.find(qn("w:rFonts"))
        if rf is None:
            rf = OxmlElement("w:rFonts"); rpr.append(rf)
        for a in ("w:asciiTheme", "w:hAnsiTheme", "w:eastAsiaTheme", "w:cstheme"):
            if rf.get(qn(a)) is not None:
                del rf.attrib[qn(a)]
        for a in ("w:ascii", "w:hAnsi", "w:eastAsia", "w:cs"):
            rf.set(qn(a), FONT)
        h.paragraph_format.space_before = Pt(12)
        h.paragraph_format.space_after = Pt(6)
        h.paragraph_format.keep_with_next = True
        h.paragraph_format.line_spacing = 2.0 if name != "Title" else 1.5
    # nomor baris berlanjut (wajib di AiC)
    ln = OxmlElement("w:lnNumType")
    ln.set(qn("w:countBy"), "1"); ln.set(qn("w:restart"), "continuous"); ln.set(qn("w:distance"), "283")
    sec._sectPr.append(ln)
    # nomor halaman di footer
    p = sec.footer.paragraphs[0]
    p.alignment = WD_ALIGN_PARAGRAPH.CENTER
    run = p.add_run()
    for tag, text in (("begin", None), (None, "PAGE"), ("end", None)):
        if tag:
            el = OxmlElement("w:fldChar"); el.set(qn("w:fldCharType"), tag)
        else:
            el = OxmlElement("w:instrText"); el.set(qn("xml:space"), "preserve"); el.text = text
        run._r.append(el)


def no_line_numbers(paragraph):
    ppr = paragraph._p.get_or_add_pPr()
    el = OxmlElement("w:suppressLineNumbers")
    ppr.append(el)


# ───────────── teks sebaris: **tebal**, *miring* ─────────────
TOKEN = re.compile(r"(\*\*[^*]+\*\*|\*[^*]+\*)")


def add_inline(par, text, size=None, bold=False, italic=False):
    for part in TOKEN.split(text):
        if not part:
            continue
        b, i = bold, italic
        if part.startswith("**") and part.endswith("**"):
            part, b = part[2:-2], True
        elif part.startswith("*") and part.endswith("*") and len(part) > 1:
            part, i = part[1:-1], True
        r = par.add_run(part)
        r.bold, r.italic = b, i
        if size:
            r.font.size = Pt(size)


def caption(doc, text, before=False):
    p = doc.add_paragraph()
    p.paragraph_format.line_spacing = 1.15
    p.paragraph_format.space_before = Pt(4 if before else 6)
    p.paragraph_format.space_after = Pt(6 if before else 12)
    p.paragraph_format.keep_with_next = before
    m = re.match(r"((?:Table|Fig\.|Tabel|Gambar) \d+\.)(.*)", text)
    if m:
        r = p.add_run(m.group(1)); r.bold = True; r.font.size = Pt(10)
        add_inline(p, m.group(2), size=10)
    else:
        add_inline(p, text, size=10)
    return p


def set_cell_border(cell, **edges):
    tcpr = cell._tc.get_or_add_tcPr()
    borders = tcpr.find(qn("w:tcBorders"))
    if borders is None:
        borders = OxmlElement("w:tcBorders"); tcpr.append(borders)
    for edge, val in edges.items():
        el = OxmlElement(f"w:{edge}")
        el.set(qn("w:val"), val); el.set(qn("w:sz"), "8"); el.set(qn("w:color"), "000000")
        borders.append(el)


def add_table(doc, rows):
    """rows: list of list of str (baris pertama = kepala). Gaya tiga garis."""
    ncol = len(rows[0])
    t = doc.add_table(rows=len(rows), cols=ncol)
    t.alignment = WD_TABLE_ALIGNMENT.CENTER
    t.autofit = True
    for i, row in enumerate(rows):
        for j, val in enumerate(row):
            cell = t.cell(i, j)
            p = cell.paragraphs[0]
            p.paragraph_format.line_spacing = 1.0
            p.paragraph_format.space_before = Pt(1); p.paragraph_format.space_after = Pt(1)
            add_inline(p, val.strip(), size=9, bold=(i == 0))
            edges = {}
            if i == 0:
                edges.update(top="single", bottom="single")
            if i == len(rows) - 1:
                edges["bottom"] = "single"
            if edges:
                set_cell_border(cell, **edges)
    doc.add_paragraph().paragraph_format.line_spacing = 1.0
    return t


def per_class_rows():
    d = pd.read_csv(ROOT / "outputs" / "results" / "benchmark_per_class_iou.csv", index_col=0)
    cols = ["segformer", "unet_effnet", "deeplabv3", "yolov11"]
    T = TXT[LANG]
    rows = [[T["class"], "SegFormer", "UNet-EffNet", "DeepLabV3+", "YOLO11"]]
    objects = {"bearing", "drainage", "expansion joint", "protective equipment", "joint tape", "restformwork"}
    order = [c for c in d.index if c != "MEAN" and c not in objects] + sorted(objects)
    for c in order + ["MEAN"]:
        vals = d.loc[c, cols].astype(float)
        best = vals.max()
        name = T["mean"] if c == "MEAN" else (c + (T["object"] if c in objects else ""))
        fmt = [f"{v:.3f}".replace(".", T["dec"]) for v in vals]
        rows.append([name] + [f"**{x}**" if v == best else x for x, v in zip(fmt, vals)])
    return rows


# ───────────── pengurai markdown sederhana ─────────────
CITE = re.compile(r"\[(@[^\]]+)\]")


def number_citations(text):
    """Ganti [@a; @b] dengan [1, 2] menurut urutan rujukan pertama (gaya bernomor AiC),
    lalu kembalikan teks dan daftar referensi berurutan."""
    import json
    refs = json.loads(REFS.read_text(encoding="utf-8"))
    order = []

    def rep(m):
        keys = [k.strip().lstrip("@") for k in m.group(1).split(";")]
        nums = []
        for k in keys:
            if k not in refs:
                raise KeyError(f"referensi tidak ada di references.json: {k}")
            if k not in order:
                order.append(k)
            nums.append(order.index(k) + 1)
        nums = sorted(set(nums))
        parts, run = [], [nums[0]]
        for x in nums[1:]:
            if x == run[-1] + 1:
                run.append(x)
            else:
                parts.append(run); run = [x]
        parts.append(run)
        return "[" + ", ".join(f"{r[0]}–{r[-1]}" if len(r) > 2 else ", ".join(map(str, r))
                               for r in parts) + "]"

    text = CITE.sub(rep, text)
    unused = [k for k in refs if k not in order]
    if unused:
        print("peringatan: referensi tidak dikutip:", unused)
    return text, [refs[k] for k in order]


def build():
    text, reflist = number_citations(MD.read_text(encoding="utf-8"))
    text = text.replace("<!-- generated from references.json by build_docx.py -->",
                        "\n".join(f"{i}. {r}" for i, r in enumerate(reflist, 1)))
    lines = text.splitlines()
    doc = Document()
    setup(doc)

    i, n = 0, len(lines)
    title = lines[0].lstrip("# ").strip()
    p = doc.add_paragraph(style="Title"); add_inline(p, title)
    p.alignment = WD_ALIGN_PARAGRAPH.LEFT
    for txt in TXT[LANG]["authors"]:
        p = doc.add_paragraph(); add_inline(p, txt)
        p.paragraph_format.line_spacing = 1.5
    i = 1
    pending_caption = None
    table_buf = []

    def flush_table():
        nonlocal table_buf, pending_caption
        if not table_buf:
            return
        rows = [[c for c in r.strip().strip("|").split("|")] for r in table_buf
                if not re.match(r"^\|\s*-", r)]
        if pending_caption:
            caption(doc, pending_caption, before=True); pending_caption = None
        add_table(doc, rows)
        table_buf = []

    while i < n:
        line = lines[i]
        s = line.strip()
        if s.startswith("|"):
            table_buf.append(s); i += 1; continue
        flush_table()
        if not s:
            i += 1; continue
        if s.startswith("### "):
            doc.add_heading(s[4:], level=3)
        elif s.startswith("## "):
            head = s[3:]
            if head in TXT[LANG]["break"]:
                doc.add_paragraph().add_run().add_break(WD_BREAK.PAGE)
            doc.add_heading(head, level=2 if head[0].isdigit() else 2)
        elif s.startswith("Table: "):
            pending_caption = s[7:]
        elif s == "[[TABLE_PER_CLASS]]":
            caption(doc, TXT[LANG]["t5"], before=True)
            add_table(doc, per_class_rows())
        elif s.startswith("!["):
            m = re.match(r"!\[(.*)\]\((.*)\)", s)
            cap, path = m.group(1), PAPER / m.group(2)
            key = path.stem.split("_")[0]
            p = doc.add_paragraph(); p.alignment = WD_ALIGN_PARAGRAPH.CENTER
            p.paragraph_format.line_spacing = 1.0; p.paragraph_format.keep_with_next = True
            p.add_run().add_picture(str(path), width=Cm(FIG_WIDTH.get(key, 16)))
            no_line_numbers(p)
            caption(doc, cap)
        elif re.match(r"^- ", s):
            p = doc.add_paragraph(style="List Bullet"); add_inline(p, s[2:])
        elif re.match(r"^\d+\. ", s):
            num, rest = s.split(" ", 1)
            p = doc.add_paragraph()
            p.paragraph_format.left_indent = Cm(0.9); p.paragraph_format.first_line_indent = Cm(-0.6)
            add_inline(p, f"{num} {rest}")
        else:
            p = doc.add_paragraph(); add_inline(p, s)
        i += 1
    flush_table()
    for st in ("List Bullet",):
        doc.styles[st].font.name = FONT
    doc.core_properties.title = title
    doc.core_properties.author = ""
    doc.save(OUT)
    print("tersimpan", OUT)


def build_highlights():
    lines = MD.read_text(encoding="utf-8").splitlines()
    s = lines.index("## Highlights")
    items = []
    for l in lines[s + 1:]:
        if l.startswith("## "):
            break
        if l.startswith("- "):
            items.append(l[2:])
    doc = Document(); setup(doc)
    doc.add_heading("Highlights", level=2)
    for it in items:
        assert len(it) <= 125, (len(it), it)
        doc.add_paragraph(it, style="List Bullet")
    out = PAPER / "highlights_AiC.docx"
    doc.save(out)
    print("tersimpan", out, [len(x) for x in items])


if __name__ == "__main__":
    import sys
    if len(sys.argv) > 1 and sys.argv[1] == "id":
        LANG, MD, OUT = "id", PAPER / "manuscript_id.md", PAPER / "manuscript_id.docx"
        build()
    else:
        build()
        build_highlights()
