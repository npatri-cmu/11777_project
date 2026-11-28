"""Qualitative example for the poster: full image (attention peak, GT, located region) + the zoomed crop.

    python poster/make_example.py direct_attributes/sa_16306 poster/fig/example.jpg   (run from the repo root, rq1 env)
"""
import json, sys
from PIL import Image, ImageDraw, ImageFont
sys.path.insert(0, "/u/xwang93/11777/11777_project")
from rq1grounding import geometry as G
from rq1grounding.data import load_vstar

qid, out = sys.argv[1], sys.argv[2]
import os
FONT = os.path.join(os.environ.get("POSTER_FONT_DIR", ""), "LiberationSans-Bold.ttf")
if not os.path.exists(FONT):
    FONT = "/usr/share/fonts/dejavu-sans-fonts/DejaVuSans-Bold.ttf"
ORANGE, BLUE, GREEN = (255, 147, 0), (0, 150, 255), (0, 142, 0)
def load(d): return {r["qid"]: r for r in map(json.loads, open(f"outputs/align/{d}/per_sample.jsonl"))}
b, h = load("base_vstar")[qid], load("basehi_vstar")[qid]
s = {x.qid: x for x in load_vstar("data/vstar")}[qid]
img = Image.open(s.image_path).convert("RGB")
W, H = img.size
o, oh = b["objects"][0], h["objects"][0]
gt, hi, peak = o["boxes"][0], oh["explicit_hi"]["box"], o["peak"]
region = G.expand(G.union_box([hi]), W, H, 0.5, 0.15)
# canvas: left panel = full image, right panel = zoomed crop, same height
PW = 2000; PH = round(PW * H / W); GAP = 90; CW = PH
can = Image.new("RGB", (PW + GAP + CW, PH), "white")
full = img.resize((PW, PH), Image.LANCZOS)
d = ImageDraw.Draw(full)
f = ImageFont.truetype(FONT, 128)
def label(d, xy, text, color, anchor="la"):
    x, y = xy
    bb = d.textbbox((x, y), text, font=f, anchor=anchor)
    d.rectangle([bb[0] - 14, bb[1] - 10, bb[2] + 14, bb[3] + 10], fill="white")
    d.text((x, y), text, font=f, fill=color, anchor=anchor)
px, py = peak[0] * PW, peak[1] * PH
r = 46
d.line([px - r, py - r, px + r, py + r], fill=ORANGE, width=16); d.line([px - r, py + r, px + r, py - r], fill=ORANGE, width=16)
d.ellipse([px - 80, py - 80, px + 80, py + 80], outline=ORANGE, width=10)
label(d, (px, py - 250), "attention peak", ORANGE, "ma")
x1, y1, x2, y2 = [v * k for v, k in zip(region, (PW, PH, PW, PH))]
d.rectangle([x1, y1, x2, y2], outline=BLUE, width=12)
label(d, (x2, y2 + 40), "located at high res", BLUE, "ra")
can.paste(full, (0, 0))
crop = img.crop(G.to_px(region, W, H)).resize((CW, PH), Image.LANCZOS)
dc = ImageDraw.Draw(crop)
rw, rh = region[2] - region[0], region[3] - region[1]
g = [(gt[0] - region[0]) / rw * CW, (gt[1] - region[1]) / rh * PH, (gt[2] - region[0]) / rw * CW, (gt[3] - region[1]) / rh * PH]
dc.rectangle([g[0] - 14, g[1] - 14, g[2] + 14, g[3] + 14], outline=GREEN, width=12)
label(dc, ((g[0] + g[2]) / 2, g[3] + 50), "the " + o["name"], GREEN, "ma")
dc.rectangle([0, 0, CW - 1, PH - 1], outline=BLUE, width=20)
can.paste(crop, (PW + GAP, 0))
dd = ImageDraw.Draw(can)
dd.line([x2, y1, PW + GAP, 0], fill=BLUE, width=8); dd.line([x2, y2, PW + GAP, PH - 1], fill=BLUE, width=8)
can.save(out, quality=92)
print(out, can.size, "peak", peak, "gt", gt, "hi", hi, "region", region, s.question, s.options, s.answer_idx, b["results"]["base"]["pred"], h["results"]["crop_explicit_hi"]["pred"])
