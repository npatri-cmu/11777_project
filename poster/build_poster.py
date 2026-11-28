"""Build the poster draft (36 x 30 in) from the course PowerPoint template: idea 1 in columns 1-2, column 3 reserved for idea 2.

    python poster/build_poster.py PosterTemplate36in-wide-2025-POWERPOINT.pptx poster/idea1_poster_draft.pptx

Writes three files: the .pptx (built on the template; charts are native PowerPoint charts, right-click > Edit Data),
a .pdf of the same layout at the same page size, and a .preview.png. The PDF and the preview are drawn by this
script (reportlab / Pillow, Arial-compatible Liberation Sans metrics), not exported from PowerPoint, because no
PowerPoint renderer is available on Delta. Needs python-pptx, Pillow and reportlab. All numbers are in the DATA block.
"""

import os
import sys

from PIL import Image, ImageDraw, ImageFont
from pptx import Presentation
from pptx.chart.data import CategoryChartData
from pptx.dml.color import RGBColor
from pptx.enum.chart import XL_CHART_TYPE, XL_LABEL_POSITION, XL_LEGEND_POSITION, XL_TICK_MARK
from pptx.enum.dml import MSO_THEME_COLOR
from pptx.enum.shapes import MSO_SHAPE
from pptx.enum.text import MSO_ANCHOR, PP_ALIGN
from pptx.oxml.ns import qn
from pptx.util import Inches, Pt

HERE = os.path.dirname(os.path.abspath(__file__))
FONT_DIRS = [os.environ.get("POSTER_FONT_DIR", ""), "/usr/share/fonts/liberation-sans", "/usr/share/fonts/dejavu-sans-fonts"]
FONT_NAMES = [("LiberationSans-Regular.ttf", "LiberationSans-Bold.ttf"), ("DejaVuSans.ttf", "DejaVuSans-Bold.ttf")]
REG = BOLD = None
for d in FONT_DIRS:
    for r, b in FONT_NAMES:
        if d and os.path.exists(os.path.join(d, r)) and REG is None:
            REG, BOLD = os.path.join(d, r), os.path.join(d, b)

# ---- template style
RED = "C00000"  # the template's title / heading colour
BLACK = "000000"
PEACH = "FFE9CC"  # the template's highlight box
# chart colours: theme colour (follows the template theme) + the rgb used in the preview
ORANGE = (MSO_THEME_COLOR.ACCENT_1, 0.0, "FF9300")
BLUE = (MSO_THEME_COLOR.TEXT_2, 0.0, "0096FF")
GRAY = (MSO_THEME_COLOR.BACKGROUND_2, -0.25, "A0A0A0")
PALE = (MSO_THEME_COLOR.BACKGROUND_2, 0.0, "D5D5D5")
H_PT, B_PT, C_PT = 46, 32, 28  # heading, body, caption / chart text (template minimum: 28)
LS = 1.2  # line height / font size
BULLET = chr(0x2022)

# ---- DATA (V* Bench, 191 questions, Qwen3-VL-8B-Instruct; VG = Visual Genome small-object questions, n = 1000)
D = dict(
    acc_right_vstar=83.9, acc_else_vstar=60.6, acc_right_vg=88.0, acc_else_vg=71.9,
    looks_base=45.5, looks_lora=73.3, acc_base=71.2, acc_lora=67.5,
    region_native=91.1, crop_gt=95.3,
    main=[("Base, 1k tokens", 71.2, GRAY), ("Direct, 3.3k tokens", 83.8, GRAY),
          ("Zoom: own box, 1k", 81.2, GRAY), ("Zoom: box at 2k (ours)", 89.0, ORANGE), ("Zoom: box at 3.3k (ours)", 89.5, ORANGE),
          ("+ grounding LoRA (ours)", 91.6, ORANGE), ("Zoom: true box (bound)", 95.3, PALE)],
)

DPI = 60  # preview pixels per inch
SC = 4  # measuring scale: font pixels per point


def rgb(h):
    return RGBColor.from_string(h)


def pil_font(pt, bold=False, scale=SC):
    return ImageFont.truetype(BOLD if bold else REG, max(1, int(round(pt * scale))))


def wrap(runs, size, width_in):
    """runs: [(text, bold, colour)] -> lines of [(word, bold, colour)], wrapped to width_in at `size` pt."""
    words = []
    for text, bold, col in runs:
        for i, w in enumerate(text.split(" ")):
            if w:
                words.append((w, bold, col))
    maxw, lines, cur, curw = width_in * 72 * SC, [], [], 0.0
    space = pil_font(size).getlength(" ")
    for w, bold, col in words:
        ww = pil_font(size, bold).getlength(w)
        if cur and curw + space + ww > maxw:
            lines.append(cur)
            cur, curw = [], 0.0
        curw += (space if cur else 0) + ww
        cur.append((w, bold, col))
    if cur:
        lines.append(cur)
    return lines


def P(text, size=B_PT, bold=False, color=BLACK, bullet=False, before=0, align="l"):
    """Paragraph. `text` is a string or a list of runs (text, bold[, colour])."""
    runs = [(text, bold, color)] if isinstance(text, str) else [(r[0], r[1], r[2] if len(r) > 2 else color) for r in text]
    for a, b in (("p = ", "p\u00a0=\u00a0"), ("p < ", "p\u00a0<\u00a0"), ("n = ", "n\u00a0=\u00a0")):  # keep "p = 0.01" on one line
        runs = [(t.replace(a, b), bo, c) for t, bo, c in runs]
    return dict(runs=runs, size=size, bullet=bullet, before=before, align=align)


def wid(t, size, bold=False):
    """Width of a string in inches."""
    return pil_font(size, bold).getlength(t) / SC / 72


class PilBackend:
    """Raster preview (DPI pixels per inch). Coordinates are inches from the top-left corner."""

    def __init__(self, W, H):
        self.im = Image.new("RGB", (int(W * DPI), int(H * DPI)), "white")
        self.d = ImageDraw.Draw(self.im)

    @staticmethod
    def px(v):
        return int(round(v * DPI))

    def text(self, x, y, t, size, bold, color):
        self.d.text((self.px(x), self.px(y)), t, font=pil_font(size, bold, DPI / 72), fill="#" + color)

    def rect(self, x, y, w, h, fill, r=0.0):
        self.d.rounded_rectangle([self.px(x), self.px(y), self.px(x + w), self.px(y + h)], radius=self.px(r), fill="#" + fill)

    def line(self, x1, y1, x2, y2, color, width_pt=1.5):
        self.d.line([self.px(x1), self.px(y1), self.px(x2), self.px(y2)], fill="#" + color, width=max(1, int(width_pt * DPI / 72)))

    def image(self, path, x, y, w, h):
        self.im.paste(Image.open(path).convert("RGB").resize((self.px(w), self.px(h))), (self.px(x), self.px(y)))

    def save(self, path):
        self.im.save(path)


class PdfBackend:
    """Vector PDF at the exact slide size, with embedded fonts and selectable text."""

    def __init__(self, W, H, path):
        from reportlab.pdfbase import pdfmetrics
        from reportlab.pdfbase.ttfonts import TTFont
        from reportlab.pdfgen import canvas

        pdfmetrics.registerFont(TTFont("PosterSans", REG))
        pdfmetrics.registerFont(TTFont("PosterSans-Bold", BOLD))
        self.H = H
        self.c = canvas.Canvas(path, pagesize=(W * 72, H * 72))
        self.c.setTitle("Does the Model Look Where It Answers? (poster draft)")

    def _fill(self, color):
        from reportlab.lib.colors import HexColor

        self.c.setFillColor(HexColor("#" + color))

    def text(self, x, y, t, size, bold, color):
        self._fill(color)
        self.c.setFont("PosterSans-Bold" if bold else "PosterSans", size)
        self.c.drawString(x * 72, (self.H - y) * 72 - 0.905 * size, t)  # y = top of the line (ascender)

    def rect(self, x, y, w, h, fill, r=0.0):
        self._fill(fill)
        if r > 0:
            self.c.roundRect(x * 72, (self.H - y - h) * 72, w * 72, h * 72, r * 72, stroke=0, fill=1)
        else:
            self.c.rect(x * 72, (self.H - y - h) * 72, w * 72, h * 72, stroke=0, fill=1)

    def line(self, x1, y1, x2, y2, color, width_pt=1.5):
        from reportlab.lib.colors import HexColor

        self.c.setStrokeColor(HexColor("#" + color))
        self.c.setLineWidth(width_pt)
        self.c.line(x1 * 72, (self.H - y1) * 72, x2 * 72, (self.H - y2) * 72)

    def image(self, path, x, y, w, h):
        self.c.drawImage(path, x * 72, (self.H - y - h) * 72, w * 72, h * 72)

    def save(self, path=None):
        self.c.showPage()
        self.c.save()


class Multi:
    """Send every drawing call to all backends."""

    def __init__(self, backs):
        self.backs = backs

    def __getattr__(self, name):
        return lambda *a, **k: [getattr(b, name)(*a, **k) for b in self.backs]


def indent_in(p):
    return p["size"] * 0.95 / 72 if p["bullet"] else 0.0


def text_height(paras, w):
    h = 0.0
    for i, p in enumerate(paras):
        n = len(wrap(p["runs"], p["size"], w - indent_in(p)))
        h += n * p["size"] * LS / 72 + (p["before"] / 72 if i else 0)
    return h


class Poster:
    def __init__(self, template, pdf_path):
        self.prs = Presentation(template)
        self.slide = self.prs.slides[0]
        self.W, self.H = self.prs.slide_width / 914400, self.prs.slide_height / 914400
        self.pil, self.pdf = PilBackend(self.W, self.H), PdfBackend(self.W, self.H, pdf_path)
        self.g = Multi([self.pil, self.pdf])
        self.boxes = []  # (name, x, y, w, h) for the overlap / margin check

    # ---------- primitives

    def _draw_text(self, x, y, w, paras, h=None, anchor="t"):
        th = text_height(paras, w)
        cy = y + ((h - th) / 2 if (h and anchor == "ctr") else (h - th if (h and anchor == "b") else 0))
        for i, p in enumerate(paras):
            ind = indent_in(p)
            if i:
                cy += p["before"] / 72
            lines = wrap(p["runs"], p["size"], w - ind)
            for li, line in enumerate(lines):
                sz, sp = p["size"], wid(" ", p["size"])
                lw = sum(wid(t, sz, b) for t, b, _ in line) + sp * (len(line) - 1)
                cx = x + ind if p["align"] == "l" else x + (w - lw) / 2
                if p["bullet"] and li == 0:
                    self.g.text(x, cy, BULLET, sz, False, BLACK)
                chunks = []  # consecutive words of one style are drawn as one string
                for t, b, col in line:
                    if chunks and chunks[-1][1:] == (b, col):
                        chunks[-1] = (chunks[-1][0] + " " + t, b, col)
                    else:
                        chunks.append((t, b, col))
                for t, b, col in chunks:
                    self.g.text(cx, cy, t, sz, b, col)
                    cx += wid(t, sz, b) + sp
                cy += sz * LS / 72
        return th

    def _fill_frame(self, tf, paras):
        tf.word_wrap = True
        for i, p in enumerate(paras):
            para = tf.paragraphs[0] if i == 0 else tf.add_paragraph()
            para.alignment = PP_ALIGN.CENTER if p["align"] == "ctr" else PP_ALIGN.LEFT
            if i and p["before"]:
                para.space_before = Pt(p["before"])
            pPr = para._p.get_or_add_pPr()
            if p["bullet"]:
                ind = int(Inches(indent_in(p)))
                pPr.set("marL", str(ind))
                pPr.set("indent", str(-ind))
                bf = pPr.makeelement(qn("a:buFont"), {"typeface": "Arial"})
                bc = pPr.makeelement(qn("a:buChar"), {"char": "•"})
                pPr.append(bf)
                pPr.append(bc)
            else:
                pPr.set("marL", "0")
                pPr.set("indent", "0")
                pPr.append(pPr.makeelement(qn("a:buNone"), {}))
            for text, bold, col in p["runs"]:
                r = para.add_run()
                r.text = text + " " if (text, bold, col) != p["runs"][-1] and not text.endswith(" ") else text
                r.font.size, r.font.bold, r.font.name = Pt(p["size"]), bold, "Arial"
                r.font.color.rgb = rgb(col)

    def text(self, x, y, w, paras, name, h=None):
        """Text box with zero insets; returns its height (measured unless given)."""
        th = text_height(paras, w)
        h = h or th
        tb = self.slide.shapes.add_textbox(Inches(x), Inches(y), Inches(w), Inches(h))
        tb.name = name
        tf = tb.text_frame
        tf.margin_left = tf.margin_right = tf.margin_top = tf.margin_bottom = 0
        tf.vertical_anchor = MSO_ANCHOR.TOP
        self._fill_frame(tf, paras)
        self._draw_text(x, y, w, paras)
        self.boxes.append((name, x, y, w, h))
        return h

    def picture(self, x, y, w, path, name):
        im = Image.open(path)
        h = w * im.size[1] / im.size[0]
        pic = self.slide.shapes.add_picture(path, Inches(x), Inches(y), Inches(w), Inches(h))
        pic.name = name
        self.g.image(path, x, y, w, h)
        self.boxes.append((name, x, y, w, h))
        return h

    def box(self, x, y, w, h, paras, name, fill=PEACH, shape=MSO_SHAPE.ROUNDED_RECTANGLE, pad=0.3):
        sp = self.slide.shapes.add_shape(shape, Inches(x), Inches(y), Inches(w), Inches(h))
        sp.name = name
        sp.fill.solid()
        sp.fill.fore_color.rgb = rgb(fill)
        sp.line.fill.background()
        sp.shadow.inherit = False
        tf = sp.text_frame
        tf.margin_left = tf.margin_right = Inches(pad)
        tf.margin_top = tf.margin_bottom = Inches(0.1)
        tf.vertical_anchor = MSO_ANCHOR.MIDDLE
        self._fill_frame(tf, paras)
        r = 0.5 * h if shape == MSO_SHAPE.OVAL else 0.1667 * min(w, h)
        self.g.rect(x, y, w, h, fill, r)
        self._draw_text(x + pad, y, w - 2 * pad, paras, h=h, anchor="ctr")
        self.boxes.append((name, x, y, w, h))
        need = text_height(paras, w - 2 * pad) + 0.2
        if need > h + 1e-6:
            print(f"!! text overflows box {name}: needs {need:.2f} in, has {h:.2f} in")
        return h

    def chart(self, x, y, w, h, cats, series, name, horizontal=False, point_colors=None, vmax=110):
        """series: [(name, values, colour)]. Native clustered bar/column chart with value labels, no value axis."""
        cd = CategoryChartData()
        cd.categories = cats
        for n, v, _ in series:
            cd.add_series(n, v)
        kind = XL_CHART_TYPE.BAR_CLUSTERED if horizontal else XL_CHART_TYPE.COLUMN_CLUSTERED
        gf = self.slide.shapes.add_chart(kind, Inches(x), Inches(y), Inches(w), Inches(h), cd)
        gf.name = name
        ch = gf.chart
        ch.font.size, ch.font.name = Pt(C_PT), "Arial"
        ch.has_title = False
        ch.has_legend = len(series) > 1
        if ch.has_legend:
            ch.legend.position = XL_LEGEND_POSITION.TOP
            ch.legend.include_in_layout = False
            ch.legend.font.size = Pt(C_PT)
        va, ca = ch.value_axis, ch.category_axis
        va.minimum_scale, va.maximum_scale = 0, vmax
        va.has_major_gridlines = False
        va.visible = False
        ca.has_major_gridlines = False
        ca.major_tick_mark = XL_TICK_MARK.NONE
        ca.tick_labels.font.size = Pt(C_PT)
        ca.format.line.color.rgb = rgb("7F7F7F")
        if horizontal:
            ca.reverse_order = True
        plot = ch.plots[0]
        plot.gap_width, plot.overlap = (45 if horizontal else 70), -8
        plot.has_data_labels = True
        dl = plot.data_labels
        dl.font.size, dl.number_format, dl.number_format_is_linked = Pt(C_PT), "0.0", False
        dl.position = XL_LABEL_POSITION.OUTSIDE_END

        def paint(fmt, c):
            fmt.fill.solid()
            fmt.fill.fore_color.theme_color = c[0]
            if c[1]:
                fmt.fill.fore_color.brightness = c[1]

        for s, (_, _, c) in zip(plot.series, series):
            paint(s.format, c)
            s.invert_if_negative = False
        if point_colors:
            for i, c in enumerate(point_colors):
                paint(plot.series[0].points[i].format, c)
        self._draw_chart(x, y, w, h, cats, series, horizontal, point_colors, vmax)
        self.boxes.append((name, x, y, w, h))
        return h

    def _draw_chart(self, x, y, w, h, cats, series, horizontal, point_colors, vmax):
        g, lh = self.g, C_PT * LS / 72
        cw = lambda t: wid(t, C_PT)  # noqa: E731
        top = y + (lh + 0.15 if len(series) > 1 else 0.05)
        if len(series) > 1:  # legend
            total = sum(0.45 + cw(n) + 0.5 for n, _, _ in series) - 0.5
            cx = x + (w - total) / 2
            for n, _, c in series:
                g.rect(cx, y + 0.08, 0.3, 0.3, c[2])
                g.text(cx + 0.42, y, n, C_PT, False, BLACK)
                cx += 0.45 + cw(n) + 0.5
        ns, nc = len(series), len(cats)
        if horizontal:
            lab = max(cw(c) for c in cats) + 0.4
            if lab > 0.62 * w:
                print(f"!! chart category labels need {lab:.1f} in of {w:.1f} in")
            x0, pw, slot = x + lab, w - lab - 0.1, (y + h - top) / nc
            for i, c in enumerate(cats):
                g.text(x0 - 0.3 - cw(c), top + slot * (i + 0.5) - lh / 2 + 0.03, c, C_PT, False, BLACK)
                bh = slot * 0.69 / ns
                for j, (_, v, col) in enumerate(series):
                    colr = (point_colors[i] if point_colors else col)[2]
                    by = top + slot * i + slot * 0.155 + j * bh
                    bw = pw * v[i] / vmax
                    g.rect(x0, by, bw, bh * 0.95, colr)
                    g.text(x0 + bw + 0.1, by + bh / 2 - lh / 2 + 0.03, f"{v[i]:.1f}", C_PT, False, BLACK)
            g.line(x0, top, x0, y + h, "7F7F7F")
        else:
            base, slot = y + h - lh - 0.2, w / nc
            ph = base - top - lh - 0.1
            for i, c in enumerate(cats):
                g.text(x + slot * (i + 0.5) - cw(c) / 2, base + 0.12, c, C_PT, False, BLACK)
                if cw(c) > slot - 0.2:
                    print(f"!! chart category label too wide: {c}")
                bw = slot * 0.59 / ns
                for j, (_, v, col) in enumerate(series):
                    bx = x + slot * i + slot * 0.205 + j * bw
                    bh = ph * v[i] / vmax
                    g.rect(bx, base - bh, bw * 0.95, bh, col[2])
                    t = f"{v[i]:.1f}"
                    g.text(bx + bw * 0.95 / 2 - cw(t) / 2, base - bh - lh + 0.03, t, C_PT, False, BLACK)
            g.line(x, base, x + w, base, "7F7F7F")

    # ---------- template shapes
    def shape(self, name):
        return next(s for s in self.slide.shapes if s.name == name)

    def remove(self, name):
        sp = self.shape(name)
        for blip in sp._element.iter(qn("a:blip")):
            self.slide.part.drop_rel(blip.get(qn("r:embed")))
        sp._element.getparent().remove(sp._element)

    def set_runs(self, name, texts, size=None):
        """Replace the text of a template shape run by run, keeping its formatting."""
        sp = self.shape(name)
        runs = [r for p in sp.text_frame.paragraphs for r in p.runs]
        assert len(runs) == len(texts), (name, len(runs))
        for r, t in zip(runs, texts):
            r.text = t
            if size:
                r.font.size = Pt(size)
        if size:  # line breaks and the paragraph end mark carry their own size
            for el in sp._element.iter(qn("a:rPr"), qn("a:endParaRPr")):
                if el.get("sz"):
                    el.set("sz", str(size * 100))
        return sp

    def check(self, margin=0.8):
        ok = True
        for n, x, y, w, h in self.boxes:
            if x < margin - 1e-6 or y < margin - 1e-6 or x + w > self.W - margin + 1e-6 or y + h > self.H - margin + 1e-6:
                print(f"!! {n} breaks the {margin} in margin: x {x:.2f}-{x + w:.2f}, y {y:.2f}-{y + h:.2f}")
                ok = False
        for i, a in enumerate(self.boxes):
            for b in self.boxes[i + 1:]:
                if a[1] < b[1] + b[3] and b[1] < a[1] + a[3] and a[2] < b[2] + b[4] - 0.01 and b[2] < a[2] + a[4] - 0.01:
                    if not (a[0].startswith("Step") and b[0].startswith("Step")):
                        print(f"!! overlap: {a[0]} / {b[0]}")
                        ok = False
        return ok


def build(template, out):
    stem = out[:-5] if out.endswith(".pptx") else out
    po = Poster(template, stem + ".pdf")
    for n in ("Google Shape;92;p15", "Google Shape;93;p15", "Google Shape;96;p15", "Google Shape;97;p15", "Google Shape;99;p15"):
        po.remove(n)
    M, GAP = 0.8, 1.2
    CW = (po.W - 2 * M - 2 * GAP) / 3
    X = [M + i * (CW + GAP) for i in range(3)]  # columns 1-2: idea 1, column 3: reserved for idea 2
    TOP, BOTTOM = 4.95, 27.35
    T1, T2 = "Does the Model Look Where It Answers?", "Attention Grounding and Correctness in VLMs"

    # ---- title, authors, footnote: the template's own shapes
    t = po.set_runs("Google Shape;91;p15", [T1, T2], size=80)
    t.left, t.top, t.width, t.height = Inches(M), Inches(0.8), Inches(po.W - 2 * M), Inches(2.6)
    t.name = "Title"
    if max(wid(T1, 80, True), wid(T2, 80, True)) > po.W - 2 * M - 0.2:
        print("!! title line too wide")
    po._draw_text(M + 0.1, 0.8, po.W - 2 * M, [P(T1, 80, True, RED), P(T2, 80, True, RED)], h=2.6, anchor="ctr")
    a = po.set_runs("Google Shape;95;p15", ["[Author names]", "11-777 Multimodal Machine Learning, Carnegie Mellon University"])
    a.left, a.top, a.width, a.height = Inches(M), Inches(3.4), Inches(24), Inches(1.3)
    a.name = "Authors"
    po._draw_text(M + 0.08, 3.4, 24, [P("[Author names]", 40, True), P("11-777 Multimodal Machine Learning, Carnegie Mellon University", 40, True)], h=1.3, anchor="ctr")
    foot = ("Idea 1. Data: V* Bench (Wu & Xie, CVPR 2024), 191 questions; Visual Genome small-object questions for training and replication. "
            "Model: Qwen3-VL-8B-Instruct, frozen unless noted. Zoom-on-attention baseline follows ViCrop (Zhang et al., ICLR 2025). "
            "p-values: exact McNemar tests on paired questions. Preliminary results.   [Idea 2: add data, model and citations]")
    fsh = po.set_runs("Google Shape;98;p15", [foot])
    fsh.left, fsh.top, fsh.width, fsh.height = Inches(M), Inches(27.75), Inches(po.W - 2 * M), Inches(1.45)
    fsh.name = "Footnote"
    po._draw_text(M + 0.08, 27.75, po.W - 2 * M - 0.2, [P(foot, 24)], h=1.45, anchor="b")

    def heading(col, y, s, name):
        return po.text(X[col], y, CW, [P(s, H_PT, False, RED)], name)

    def bullets(col, y, items, name):
        return po.text(X[col], y, CW, [P(it, B_PT, bullet=True, before=10) for it in items], name)

    SEC, G = 0.55, 0.22  # gap between sections / between blocks of one section
    ends = []
    LBL = 36
    y0 = TOP + po.text(X[0], TOP, 2 * CW + GAP, [P("Idea 1: Attention grounding and zoom", LBL, True)], "Idea 1 label") + 0.3
    po.text(X[2], TOP, CW, [P("Idea 2: [title]", LBL, True)], "Idea 2 label")

    # ================= idea 1, column 1: the question, the correlation, the causal test
    y = y0
    y += heading(0, y, "Small objects break VLMs. Do they look in the wrong place?", "Heading 1") + G
    y += bullets(0, y, [
        [("Model:", True), ("Qwen3-VL-8B.", False), ("Data:", True), ("V* Bench, 191 questions on tiny objects", False)],
        [("Looks right", True), ("= attention from the object's name peaks on the object", False)],
    ], "Setup") + G
    y += po.picture(X[0], y, CW, os.path.join(HERE, "fig", "example.jpg"), "Example figure") + 0.12
    y += po.text(X[0], y, CW, [P("“What is the color of the clock?” The model looks at a door and says black. Given the zoomed region it says green.", C_PT)], "Example caption") + SEC
    y += heading(0, y, "Looking right goes with answering right, but does not cause it", "Heading 2") + G
    y += po.text(X[0], y, CW, [P("Accuracy (%) by where the attention peak lands", C_PT, True)], "Chart 1 title") + 0.08
    y += po.chart(X[0], y, CW, 3.5, ["V* (n = 191)", "Visual Genome (n = 1000)"],
                  [("Peak on the object", [D["acc_right_vstar"], D["acc_right_vg"]], BLUE),
                   ("Peak elsewhere", [D["acc_else_vstar"], D["acc_else_vg"]], GRAY)], "Chart 1 looks right vs accuracy") + G
    y += po.text(X[0], y, CW, [P("V*, before and after an attention-only LoRA (%)", C_PT, True)], "Chart 2 title") + 0.08
    y += po.chart(X[0], y, CW, 3.5, ["Looks right", "Answers right"],
                  [("Base model", [D["looks_base"], D["acc_base"]], GRAY),
                   ("+ attention LoRA", [D["looks_lora"], D["acc_lora"]], ORANGE)], "Chart 2 attention LoRA") + G
    y += bullets(0, y, ["Trained with no answer labels: attention moves (p < 1e-13), accuracy does not (p = 0.36)"], "Finding 2")
    ends.append(y)

    # ================= idea 1, column 2: the bottleneck, the method, the result
    y = y0
    y += heading(1, y, "The bottleneck is finding the object, not seeing it", "Heading 3") + G
    y += bullets(1, y, [[("Same pixels, object region cut out and upsampled:", False), ("71% → 91%", True)],
                        [("Model's own zoom contains the object:", False), ("97% correct.", True), ("It misses:", False), ("48%", True)]], "Finding 3") + SEC
    y += heading(1, y, "Locate at high resolution, answer at low resolution", "Heading 4") + G
    steps = [[("Locate:", True), ("box output at 2k+ visual tokens", False)],
             [("Zoom:", True), ("crop that box (256 tokens)", False)],
             [("Answer:", True), ("frozen model, 1k-token image + crop", False)]]
    BD = 0.8
    for i, st in enumerate(steps, 1):
        tw = CW - BD - 0.3
        hh = max(BD, text_height([P(st, B_PT)], tw))
        po.box(X[1], y + (hh - BD) / 2, BD, BD, [P(str(i), 34, True, "FFFFFF", align="ctr")], f"Step {i} badge", fill="FF9300", shape=MSO_SHAPE.OVAL, pad=0.0)
        po.text(X[1] + BD + 0.3, y + (hh - text_height([P(st, B_PT)], tw)) / 2, tw, [P(st, B_PT)], f"Step {i} text")
        y += hh + 0.12
    y += G - 0.05
    y += po.text(X[1], y, CW, [P("V* accuracy (%)", C_PT, True)], "Chart 3 title") + 0.08
    y += po.chart(X[1], y, CW, 6.6, [m[0] for m in D["main"]], [("Accuracy", [m[1] for m in D["main"]], GRAY)], "Chart 3 main results",
                  horizontal=True, point_colors=[m[2] for m in D["main"]], vmax=118) + G
    y += po.box(X[1], y, CW, 2.2, [P("71.2% → 91.6%", 72, True, RED, align="ctr"),
                                   P("on V*, answering model frozen (+20.4 points, p < 1e-7)", C_PT, align="ctr")], "Headline box") + G + 0.05
    y += bullets(1, y, ["Spend pixels on locating, not answering: answering directly at 3.3k tokens gives 83.8% (p = 0.01)",
                        "2k tokens are enough to locate (89.0%); training the locator adds +2 points (n.s.)"], "Takeaways idea 1")
    ends.append(y)

    # ================= column 3: reserved for idea 2 (placeholders for the teammates to replace)
    HOLD = "F2F2F2"
    y = y0
    y += heading(2, y, "[Idea 2 heading: state the key finding]", "Idea 2 heading 1") + G
    y += bullets(2, y, ["[Setup: model, data, method]", "[What was measured]"], "Idea 2 setup") + G
    y += po.box(X[2], y, CW, 6.2, [P("[Idea 2 figure or table]", B_PT, False, "595959", align="ctr")], "Idea 2 figure 1", fill=HOLD) + G
    y += bullets(2, y, ["[Key number or observation]"], "Idea 2 finding 1") + SEC
    y += heading(2, y, "[Idea 2 heading: second finding or method]", "Idea 2 heading 2") + G
    y += po.box(X[2], y, CW, 6.2, [P("[Idea 2 figure or table]", B_PT, False, "595959", align="ctr")], "Idea 2 figure 2", fill=HOLD) + G
    y += bullets(2, y, ["[Key number or observation]", "[Takeaway]"], "Idea 2 finding 2")
    ends.append(y)

    for i, e in enumerate(ends):
        print(f"column {i + 1} ends at {e:.2f} in (limit {BOTTOM})" + ("  !! too long" if e > BOTTOM else ""))
    po.check()
    po.prs.save(out)
    po.pdf.save()
    po.pil.save(stem + ".preview.png")
    print("saved", out, stem + ".pdf", stem + ".preview.png")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
