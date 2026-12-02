"""Figures for the idea-1 poster (run from the repo root in the rq1 env; needs data/vstar and outputs/align):

    POSTER_FONT_DIR=<dir with LiberationSans-*.ttf> python poster/make_figs.py

poster/fig/motivation.jpg  V* example: the attention peak is far from the tiny target (base run)
poster/fig/method.png      locate -> zoom -> answer on a second V* example (basehi2k run: box generated at ~2k tokens)
Both are drawn at the size they are printed (method: 13.4 in wide at 300 dpi), so every label is >= 30 pt on the poster.
"""
import json
import os
import sys

from PIL import Image, ImageDraw, ImageFont

sys.path.insert(0, os.getcwd())
from rq1grounding import geometry as G  # noqa: E402
from rq1grounding.data import load_vstar  # noqa: E402

FD = os.environ.get("POSTER_FONT_DIR", "")
REG = os.path.join(FD, "LiberationSans-Regular.ttf")
BOLD = os.path.join(FD, "LiberationSans-Bold.ttf")
SYM = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"  # check / cross marks
ORANGE, BLUE, GREEN, RED, GRAY, INK = (255, 147, 0), (0, 150, 255), (0, 142, 0), (192, 0, 0), (110, 110, 110), (0, 0, 0)
HERE = os.path.dirname(os.path.abspath(__file__))
S = {x.qid: x for x in load_vstar("data/vstar")}


def font(px, bold=False, path=None):
    return ImageFont.truetype(path or (BOLD if bold else REG), int(px))


def load(run, qid):
    for line in open(f"outputs/align/{run}/per_sample.jsonl"):
        r = json.loads(line)
        if r["qid"] == qid:
            return r
    raise KeyError(qid)


def label(d, xy, text, color, f, anchor="la", pad=14):
    bb = d.textbbox(xy, text, font=f, anchor=anchor)
    d.rectangle([bb[0] - pad, bb[1] - pad * 0.7, bb[2] + pad, bb[3] + pad * 0.7], fill="white")
    d.text(xy, text, font=f, fill=color, anchor=anchor)


def wrap(d, text, f, width):
    lines, cur = [], ""
    for w in text.split():
        t = (cur + " " + w).strip()
        if cur and d.textlength(t, font=f) > width:
            lines.append(cur)
            cur = w
        else:
            cur = t
    return lines + [cur]


def zoom_panel(img, region, size):
    W, H = img.size
    return img.crop(G.to_px(region, W, H)).resize(size, Image.LANCZOS)


def motivation(qid="direct_attributes/sa_16306", out=os.path.join(HERE, "fig", "motivation.jpg")):
    s, b = S[qid], load("base_vstar", qid)
    o = b["objects"][0]
    img = Image.open(s.image_path).convert("RGB")
    W, H = img.size
    PW = 2000
    PH = round(PW * H / W)
    GAP, CW = 110, PH  # right panel: square zoom on the true object
    can = Image.new("RGB", (PW + GAP + CW, PH), "white")
    full = img.resize((PW, PH), Image.LANCZOS)
    d = ImageDraw.Draw(full)
    f = font(150, True)
    px, py = o["peak"][0] * PW, o["peak"][1] * PH
    r = 55
    d.line([px - r, py - r, px + r, py + r], fill=ORANGE, width=18)
    d.line([px - r, py + r, px + r, py - r], fill=ORANGE, width=18)
    d.ellipse([px - 95, py - 95, px + 95, py + 95], outline=ORANGE, width=12)
    label(d, (px, py - 130), "attention peak", ORANGE, f, "md")
    gt = o["boxes"][0]
    region = G.expand(gt, W, H, 0.5, 0.15)
    x1, y1, x2, y2 = [v * k for v, k in zip(region, (PW, PH, PW, PH))]
    d.rectangle([x1, y1, x2, y2], outline=GREEN, width=12)
    label(d, ((x1 + x2) / 2, y2 + 30), "the clock", GREEN, f, "ma")
    can.paste(full, (0, 0))
    crop = zoom_panel(img, region, (CW, PH))
    dc = ImageDraw.Draw(crop)
    rw, rh = region[2] - region[0], region[3] - region[1]
    g = [(gt[0] - region[0]) / rw * CW, (gt[1] - region[1]) / rh * PH, (gt[2] - region[0]) / rw * CW, (gt[3] - region[1]) / rh * PH]
    dc.rectangle([g[0] - 16, g[1] - 16, g[2] + 16, g[3] + 16], outline=GREEN, width=12)
    dc.rectangle([0, 0, CW - 1, PH - 1], outline=GREEN, width=22)
    can.paste(crop, (PW + GAP, 0))
    dd = ImageDraw.Draw(can)
    dd.line([x2, y1, PW + GAP, 0], fill=GREEN, width=8)
    dd.line([x2, y2, PW + GAP, PH - 1], fill=GREEN, width=8)
    can.save(out, quality=92)
    print(out, can.size, "gt tokens", round(o["gt_tokens"], 2), "base pred", s.options[b["results"]["base"]["pred"]])


def arrow(d, p, q, color=GRAY, width=16, head=46):
    import math

    d.line([p, q], fill=color, width=width)
    a = math.atan2(q[1] - p[1], q[0] - p[0])
    pts = [q, (q[0] - head * math.cos(a - 0.45), q[1] - head * math.sin(a - 0.45)),
           (q[0] - head * math.cos(a + 0.45), q[1] - head * math.sin(a + 0.45))]
    d.polygon(pts, fill=color)


def method(qid="direct_attributes/sa_30935", out=os.path.join(HERE, "fig", "method.png"), dpi=300, width_in=13.4):
    s, h, b = S[qid], load("basehi2k_vstar", qid), load("base_vstar", qid)
    o = h["objects"][0]
    box = o["explicit_hi"]["box"]
    img = Image.open(s.image_path).convert("RGB")
    W, H = img.size
    region = G.expand(box, W, H, 0.5, 0.15)
    pred_lo = s.options[b["results"]["base"]["pred"]].split()[-1].rstrip(".")
    pred_hi = s.options[h["results"]["crop_explicit_hi"]["pred"]].split()[-1].rstrip(".")
    CWpx = int(width_in * dpi)
    fh, fc = font(150, True), font(125)  # 36 pt headers, 30 pt captions
    # columns: A full image | B zoomed crop | C answer
    AW, BW, CW_, G1, G2 = 1500, 1000, 1120, 200, 200
    assert AW + G1 + BW + G2 + CW_ == CWpx, CWpx
    AH = round(AW * H / W)
    xA, xB, xC = 0, AW + G1, AW + G1 + BW + G2
    yH, yP = 0, 210  # header row, panel top
    PH = max(AH, BW) + 80  # room for the answer column
    yCap = yP + PH + 60
    caps = ["Ask for the box of the “" + o["name"] + "” at ~2k tokens",
            "Crop it, resize to 256 tokens",
            "1k-token image + crop, frozen model"]
    tmp = ImageDraw.Draw(Image.new("RGB", (10, 10)))
    cap_lines = [wrap(tmp, c, fc, w) for c, w in zip(caps, (AW, BW, CW_))]
    LH = 150
    Htot = yCap + LH * max(len(c) for c in cap_lines) + 10
    can = Image.new("RGB", (CWpx, Htot), "white")
    d = ImageDraw.Draw(can)
    # headers: numbered orange badges
    for i, (x, w, t) in enumerate([(xA, AW, "Locate"), (xB, BW, "Zoom"), (xC, CW_, "Answer")], 1):
        R = 80
        tw = d.textlength(t, font=fh)
        x0 = x + (w - (2 * R + 40 + tw)) / 2
        d.ellipse([x0, yH + 10, x0 + 2 * R, yH + 10 + 2 * R], fill=ORANGE)
        d.text((x0 + R, yH + 10 + R), str(i), font=fh, fill="white", anchor="mm")
        d.text((x0 + 2 * R + 40, yH + 10 + R), t, font=fh, fill=INK, anchor="lm")
    # A: full image with the generated box
    yA = yP + (PH - AH) / 2
    can.paste(img.resize((AW, AH), Image.LANCZOS), (xA, int(yA)))
    rx1, ry1, rx2, ry2 = xA + region[0] * AW, yA + region[1] * AH, xA + region[2] * AW, yA + region[3] * AH
    d.rectangle([rx1, ry1, rx2, ry2], outline=BLUE, width=10)
    # B: the zoomed crop, linked to the box
    yB = yP + (PH - BW) / 2
    can.paste(zoom_panel(img, region, (BW, BW)), (xB, int(yB)))
    d.rectangle([xB, yB, xB + BW - 1, yB + BW - 1], outline=BLUE, width=18)
    d.line([rx2, ry1, xB, yB], fill=BLUE, width=7)
    d.line([rx2, ry2, xB, yB + BW - 1], fill=BLUE, width=7)
    # C: low-res full image + crop -> frozen model -> answer
    tw_, th_ = 520, round(520 * H / W)
    cs = th_
    plus = 110
    x0 = xC + (CW_ - (tw_ + plus + cs)) / 2
    yC = yP + 30
    lo = img.resize((1248, round(1248 * H / W)), Image.BILINEAR).resize((tw_, th_), Image.LANCZOS)  # ~1k-token input
    can.paste(lo, (int(x0), yC))
    d.text((x0 + tw_ + plus / 2, yC + th_ / 2), "+", font=fh, fill=INK, anchor="mm")
    can.paste(zoom_panel(img, region, (cs, cs)), (int(x0 + tw_ + plus), yC))
    d.rectangle([x0 + tw_ + plus, yC, x0 + tw_ + plus + cs - 1, yC + cs - 1], outline=BLUE, width=10)
    arrow(d, (xC + CW_ / 2, yC + th_ + 20), (xC + CW_ / 2, yC + th_ + 120))
    mb = [xC + 10, yC + th_ + 135, xC + CW_ - 10, yC + th_ + 135 + 270]
    d.rounded_rectangle(mb, radius=50, fill=(255, 233, 204), outline=ORANGE, width=10)
    d.text(((mb[0] + mb[2]) / 2, mb[1] + 85), "Qwen3-VL-8B", font=font(135, True), fill=INK, anchor="mm")
    d.text(((mb[0] + mb[2]) / 2, mb[1] + 200), "frozen", font=fc, fill=INK, anchor="mm")
    arrow(d, (xC + CW_ / 2, mb[3] + 15), (xC + CW_ / 2, mb[3] + 115))
    ya = mb[3] + 130
    ans = f"“{pred_hi}”"
    fa = font(150, True)
    aw = d.textlength(ans, font=fa) + 30 + d.textlength("✓", font=font(150, path=SYM))
    d.text((xC + (CW_ - aw) / 2, ya), ans, font=fa, fill=GREEN, anchor="la")
    d.text((xC + (CW_ - aw) / 2 + d.textlength(ans, font=fa) + 30, ya), "✓", font=font(150, path=SYM), fill=GREEN, anchor="la")
    assert ya + 170 <= yP + PH + 50, (ya, yP + PH)
    # arrows between columns
    arrow(d, (xB + BW + 30, yP + PH / 2), (xC - 10, yP + PH / 2))
    # captions
    for x, w, lines in zip((xA, xB, xC), (AW, BW, CW_), cap_lines):
        for i, t in enumerate(lines):
            d.text((x + w / 2, yCap + i * LH), t, font=fc, fill=INK, anchor="ma")
    can.save(out, dpi=(dpi, dpi))
    print(out, can.size, f"{can.size[1] / dpi:.2f} in tall", "| base:", pred_lo, "| ours:", pred_hi,
          "| gt tokens", round(o["gt_tokens"], 2), "| box", o["explicit_hi"]["text"].replace("\n", " "))


EQS = {  # name -> mathtext; rendered at 34 pt, 300 dpi, placed on the poster at natural size
    "eq_locate": r"$\hat{b} = \mathrm{Loc}_{\theta_0+\Delta}\,(I^{\,\mathrm{2k}},\ o)\qquad "
                 r"\hat{a} = \arg\max_{a}\ p_{\theta_0}\left(a \mid I^{\,\mathrm{1k}},\ \mathrm{zoom}(I, \hat{b}),\ q\right)$",
    "eq_ground": r"$\mathcal{L}_{\mathrm{ground}} = -\sum_{t} \log p_{\theta_0+\Delta}\left(y_t \mid y_{<t},\ I,\ o\right)$",
    "eq_attn": r"$\mathcal{L}_{\mathrm{attn}} = -\log \sum_{j \in B_o} \bar{A}_{o \rightarrow j}$",
}


def equations(pt=34, dpi=300):
    import matplotlib

    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    plt.rcParams["mathtext.fontset"] = "stix"
    for name, tex in EQS.items():
        fig = plt.figure(figsize=(0.01, 0.01))
        fig.text(0, 0, tex, fontsize=pt)
        out = os.path.join(HERE, "fig", name + ".png")
        fig.savefig(out, dpi=dpi, bbox_inches="tight", pad_inches=0.04, transparent=False, facecolor="white")
        plt.close(fig)
        im = Image.open(out)
        print(out, im.size, f"{im.size[0] / dpi:.2f} x {im.size[1] / dpi:.2f} in")


if __name__ == "__main__":
    os.makedirs(os.path.join(HERE, "fig"), exist_ok=True)
    motivation()
    method()
    equations()
