"""Build the idea-1 poster (36 x 30 in) from the course PowerPoint template, in the course's three-column layout
(left: motivation, data, methodology; wider centre: proposed method; right: main results + conclusion).

    python poster/make_figs.py            # figures (rq1 env, needs data/vstar + outputs/align)
    python poster/build_poster.py PosterTemplate36in-wide-2025-POWERPOINT.pptx poster/idea1_poster.pptx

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
H_PT, B_PT, C_PT = 44, 30, 28  # heading, body, caption / chart text (template minimum: 28)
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
        self.c.setTitle("Does the Model Look Where It Answers? (idea 1 poster)")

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
    M = 0.8
    WL, WC, WR = 9.4, 13.4, 9.4  # three columns, the centre one wider (course guideline)
    GAP = (po.W - 2 * M - WL - WC - WR) / 2
    X = [M, M + WL + GAP, M + WL + GAP + WC + GAP]
    CWS = [WL, WC, WR]
    TOP, BOTTOM = 4.75, 28.2
    T1, T2 = "Does the Model Look Where It Answers?", "Attention Grounding and Correctness in VLMs"
    FIG = lambda n: os.path.join(HERE, "fig", n)  # noqa: E731

    # ---- title + authors spanning all three columns, footnote: the template's own shapes
    t = po.set_runs("Google Shape;91;p15", [T1, T2], size=80)
    t.left, t.top, t.width, t.height = Inches(M), Inches(0.8), Inches(po.W - 2 * M), Inches(2.6)
    t.name = "Title"
    if max(wid(T1, 80, True), wid(T2, 80, True)) > po.W - 2 * M - 0.2:
        print("!! title line too wide")
    po._draw_text(M + 0.1, 0.8, po.W - 2 * M, [P(T1, 80, True, RED), P(T2, 80, True, RED)], h=2.6, anchor="ctr")
    AUTH, AFF = "Nihar Atri, Xinkun Wang, Yi Ni", "11-777 Multimodal Machine Learning, Carnegie Mellon University"
    a = po.set_runs("Google Shape;95;p15", [AUTH, AFF])
    a.left, a.top, a.width, a.height = Inches(M), Inches(3.4), Inches(24), Inches(1.3)
    a.name = "Authors"
    po._draw_text(M + 0.08, 3.4, 24, [P(AUTH, 40, True), P(AFF, 40, True)], h=1.3, anchor="ctr")
    foot = ("V* (Wu & Xie, CVPR 2024); ViCrop (Zhang et al., ICLR 2025); Visual Genome (Krishna et al., IJCV 2017); LoRA (Hu et al., ICLR 2022). "
            "p: exact McNemar test on paired questions; CI: paired bootstrap. Tokens = visual tokens per image.")
    fsh = po.set_runs("Google Shape;98;p15", [foot])
    fsh.left, fsh.top, fsh.width, fsh.height = Inches(M), Inches(28.35), Inches(po.W - 2 * M), Inches(0.85)
    fsh.name = "Footnote"
    po._draw_text(M + 0.08, 28.35, po.W - 2 * M - 0.2, [P(foot, 24)], h=0.85, anchor="b")

    def heading(c, y, s, name):
        return po.text(X[c], y, CWS[c], [P(s, H_PT, False, RED)], name)

    def bullets(c, y, items, name, size=B_PT):
        return po.text(X[c], y, CWS[c], [P(it, size, bullet=True, before=10) for it in items], name)

    def caption(c, y, s, name, bold=False):
        return po.text(X[c], y, CWS[c], [P(s, C_PT, bold)], name)

    def eq(c, y, name, label=None):
        h = 0.0
        if label:
            h += po.text(X[c], y, CWS[c], [P(label, C_PT)], name + " label") + 0.08
        im = Image.open(FIG(name + ".png"))
        w = im.size[0] / 300
        xx = X[c] + (CWS[c] - w) / 2
        po.picture(xx, y + h, w, FIG(name + ".png"), name)
        return h + w * im.size[1] / im.size[0]

    SEC, G = 0.45, 0.18
    ends = []

    # ================= LEFT: motivation, data, methodology
    c, y = 0, TOP
    y += heading(c, y, "Small objects break VLMs", "H motivation") + G
    y += bullets(c, y, [
        "Photos are shrunk to ~1k visual tokens: a small object gets less than one token",
        [("Qwen3-VL-8B answers only", False), ("71.2%", True), ("of V* questions", False)],
    ], "Motivation bullets") + G
    y += po.picture(X[c], y, WL, FIG("motivation.jpg"), "Motivation figure") + 0.1
    y += caption(c, y, "“What is the color of the clock?” Attention peaks on a door; the model says black (truth: green).",
                 "Motivation caption") + G
    y += bullets(c, y, [
        [("Midterm finding:", True), ("accuracy is 83.9% when attention peaks on the object, 60.6% when not", False)],
        [("Our question:", True), ("is looking in the wrong place the cause, or is", False), ("finding", True, RED), ("the object the bottleneck?", False)],
    ], "Question") + SEC
    y += heading(c, y, "Data and challenges", "H data") + G
    y += bullets(c, y, [
        [("V* Bench:", True), ("191 multiple-choice questions, images ~2250 × 1600 on average (115 color, 76 relative position)", False)],
        [("Tiny targets:", True), ("2/3 of objects cover ≤ 1.1 of the 1k tokens", False)],
        [("VG-needle (ours):", True), ("4k train / 1k val small-object questions built from Visual Genome boxes, for LoRA training", False)],
        [("Challenge:", True), ("more pixels for the whole image cost many tokens, and 3.3k tokens still give only 83.8%", False)],
    ], "Data bullets") + SEC
    y += heading(c, y, "Methodology", "H method") + G
    y += bullets(c, y, [
        [("Model:", True), ("Qwen3-VL-8B-Instruct; answer = most likely option", False)],
        [("Metrics:", True), ("accuracy; box hit; \u201clooks right\u201d = attention peak of the object-name tokens in the true box", False)],
        [("Controls:", True), ("direct answer at equal tokens; attention crop (ViCrop); true-box crop = upper bound", False)],
    ], "Method bullets")
    ends.append(y)

    # ================= CENTRE: proposed approach
    c, y = 1, TOP
    y += heading(c, y, "Proposed: locate at high res, answer at low res", "H proposed") + G + 0.1
    y += po.picture(X[c], y, WC, FIG("method.png"), "Method figure") + 0.12
    y += caption(c, y, "The scarf covers 0.4 visual tokens. Answering directly gives “yellow”, even at 2k tokens; "
                       "with the zoomed crop, the same frozen model says “green”.", "Method caption") + SEC
    y += eq(c, y, "eq_locate", "θ₀: frozen Qwen3-VL-8B;  Δ: optional LoRA, active only while locating;  o: object named in question q") + SEC
    y += heading(c, y, "Lightweight LoRA variants", "H lora") + G
    y += bullets(c, y, [
        [("Grounding LoRA:", True), ("trains the locator to output boxes of small objects (next-token loss on the box)", False)],
        [("Attention LoRA", True), ("(causal test, no answer labels): pulls the object-name tokens' attention into the true box", False)],
    ], "LoRA bullets")
    y += eq(c, y + 0.1, "eq_attn") + 0.1 + G
    y += bullets(c, y, [[("Answer LoRA", True), ("(baseline): cross-entropy on the option letter", False)], "All: rank 16 on attention projections (0.17% of weights), 4k VG questions, ~20 min on 1 GPU"],
                 "LoRA qa") + SEC
    y += heading(c, y, "Why it works: finding is the bottleneck", "H why") + G
    y += caption(c, y, "V* accuracy (%) by what the model is shown", "Chart W title", bold=True) + 0.05
    y += po.chart(X[c], y, WC, 3.6, ["Full image", "True region only, same pixels", "Own crop hits object", "Own crop misses object"],
                  [("Accuracy", [71.2, D["region_native"], 97.6, 48.4], GRAY)], "Chart W bottleneck", horizontal=True,
                  point_colors=[GRAY, BLUE, ORANGE, PALE], vmax=118) + 0.1
    y += caption(c, y, "The answer is in the pixels: cut out and enlarged, the same pixels give 91%. Errors come from not finding the object.",
                 "Chart W takeaway")
    ends.append(y)

    # ================= RIGHT: main results + conclusion
    c, y = 2, TOP
    y += heading(c, y, "1. +17.8 points, no training", "H r1") + G
    y += caption(c, y, "V* accuracy (%), answering model frozen", "Chart 1 title", bold=True) + 0.05
    y += po.chart(X[c], y, WR, 4.2, ["Base, 1k tokens", "Attention crop", "Own box at 1k", "Ours: box at 2k",
                                     "Ours + ground. LoRA", "True box (bound)"],
                  [("Accuracy", [71.2, 77.5, 81.2, 89.0, 91.6, D["crop_gt"]], GRAY)], "Chart 1 main", horizontal=True,
                  point_colors=[GRAY, GRAY, GRAY, ORANGE, ORANGE, PALE], vmax=122) + 0.1
    y += caption(c, y, "71.2% → 89.0% (95% CI +12.0 to +23.6, p = 2e-8). Grounding LoRA: 91.6% (+2.1, n.s.).", "Chart 1 takeaway") + SEC
    y += heading(c, y, "2. Spend tokens on locating", "H r2") + G
    y += caption(c, y, "V* accuracy (%) by tokens of the high-res pass", "Chart 2 title", bold=True) + 0.05
    y += po.chart(X[c], y, WR, 3.3, ["1k", "2k", "3.3k"],
                  [("Answer directly", [71.2, 80.1, 83.8], GRAY), ("Locate + zoom", [81.2, 89.0, 89.5], ORANGE)],
                  "Chart 2 tokens") + 0.1
    y += caption(c, y, "Same tokens, used to locate: +8.9 points at 2k (p = 0.003).", "Chart 2 takeaway") + SEC
    y += heading(c, y, "3. Attention: symptom, not cause", "H r3") + G
    y += caption(c, y, "V* (%) after LoRA training on VG-needle", "Chart 3 title", bold=True) + 0.05
    y += po.chart(X[c], y, WR, 3.3, ["Looks right", "Answers right"],
                  [("Base", [D["looks_base"], D["acc_base"]], GRAY), ("Attn. LoRA", [D["looks_lora"], D["acc_lora"]], BLUE),
                   ("Answer LoRA", [54.5, 79.1], ORANGE)], "Chart 3 causal") + 0.1
    y += caption(c, y, "Training attention moves attention (p < 1e-13), not accuracy (p = 0.36).", "Chart 3 takeaway") + SEC
    hb = max(BOTTOM - y, 2.5)
    po.box(X[c], y, WR, hb, [P("Conclusion: find first, then look", 36, True, align="ctr"),
                             P("71.2% → 89.0%", 66, True, RED, before=6, align="ctr"),
                             P("on V* with a frozen VLM, no training: locate at 2k tokens, zoom, answer. "
                               "Limits: one model, one high-res benchmark.", C_PT, before=6, align="ctr")],
           "Conclusion box", pad=0.35)
    y += hb
    ends.append(y)

    for i, e in enumerate(ends):
        print(f"column {i + 1} ends at {e:.2f} in (limit {BOTTOM})" + ("  !! too long" if e > BOTTOM + 1e-6 else ""))
    po.check()
    po.prs.save(out)
    po.pdf.save()
    po.pil.save(stem + ".preview.png")
    print("saved", out, stem + ".pdf", stem + ".preview.png")


if __name__ == "__main__":
    build(sys.argv[1], sys.argv[2])
