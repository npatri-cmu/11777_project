"""VG-needle: V*-style questions about small objects, built from Visual Genome attribute annotations.

Used as (a) training data for the alignment LoRA and (b) a held-out test set that is ~5x larger than V*.
No image overlaps with V* (V* images are SA-1B). Same question / option wording as V*:
  direct_attributes  "What is the color of the {name}?"  4 options "The color of the {name} is {c}."
  relative_position  "Is the {a} on the left or right side of the {b}?"   (or "above or below the")
Selection (per image at most one question of each category):
  * the object's head noun is unique among the image's annotated objects (so the name refers to one box)
  * the object is small on the model's token grid at --max_pixels: between --min_tokens and --max_tokens
    cells of 32x32 px, and at least --min_px pixels on each side in the original image
  * attributes: exactly one basic colour among the object's attributes
  * relations: the two boxes are clearly separated along the asked axis
Split: by image id (id % 10 == 0 -> val). Images are extracted from the VG zip on demand.

    python scripts/build_vg_needle.py --raw data/vg_raw --out data/vg_needle --n_train 4000 --n_val 1000
"""

import argparse
import io
import json
import math
import os
import random
import re
import sys
import zipfile

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rq1grounding.data import GTObject, Sample  # noqa: E402

COLORS = ["white", "black", "red", "blue", "green", "yellow", "brown", "gray", "orange", "pink", "purple"]
ALIAS = {"grey": "gray"}
NAME_OK = re.compile(r"^[a-z]+( [a-z]+){0,2}$")
SKIP_HEADS = {"sky", "grass", "snow", "water", "cloud", "clouds", "tree", "trees", "leaves", "leaf", "wall", "ground",
              "floor", "road", "sand", "shadow", "line", "lines", "letter", "letters", "writing", "word", "words",
              "spot", "spots", "stripe", "stripes", "part", "edge", "side", "background", "light", "reflection",
              "color", "paint", "patch", "area", "surface", "thing", "object", "design", "pattern", "logo", "text"}


def head(name: str) -> str:
    h = name.split()[-1]
    return h[:-1] if h.endswith("s") and not h.endswith("ss") and len(h) > 3 else h


def grid_scale(w: int, h: int, max_pixels: int) -> float:
    return min(1.0, math.sqrt(max_pixels / (w * h)))


def candidates(img: dict, objs: list, args) -> dict:
    W, H = img["width"], img["height"]
    sc = grid_scale(W, H, args.max_pixels)
    items = []
    for o in objs:
        names = o.get("names") or []
        if not names:
            continue
        name = names[0].lower().strip()
        x, y, w, h = o["x"], o["y"], o["w"], o["h"]
        x, y = max(0, x), max(0, y)
        w, h = min(w, W - x), min(h, H - y)
        if w <= 0 or h <= 0:
            continue
        cols = {ALIAS.get(a.lower().strip(), a.lower().strip()) for a in (o.get("attributes") or [])} & set(COLORS)
        items.append({"name": name, "head": head(name), "box": (x / W, y / H, (x + w) / W, (y + h) / H), "px": (w, h),
                      "tokens": w * h * sc * sc / 1024.0, "colors": sorted(cols)})
    count = {}
    for it in items:
        count[it["head"]] = count.get(it["head"], 0) + 1
    good = [it for it in items if count[it["head"]] == 1 and NAME_OK.match(it["name"]) and it["head"] not in SKIP_HEADS
            and len(it["head"]) > 2 and args.min_tokens <= it["tokens"] <= args.max_tokens and min(it["px"]) >= args.min_px
            and not any(c in it["name"].split() for c in COLORS + ["grey"])]
    return {"attr": [it for it in good if len(it["colors"]) == 1], "all": good}


def make_attr(img, it, rng) -> dict:
    c = it["colors"][0]
    opts = [c] + rng.sample([x for x in COLORS if x != c], 3)
    rng.shuffle(opts)
    return {"category": "direct_attributes", "question": f"What is the color of the {it['name']}?",
            "options": [f"The color of the {it['name']} is {o}." for o in opts], "answer_idx": opts.index(c),
            "objects": [GTObject(it["name"], [it["box"]])], "meta": {"gt_tokens": [it["tokens"]], "answer": c}}


def make_rel(img, a, b, rng, gap: float) -> dict | None:
    ax, ay = (a["box"][0] + a["box"][2]) / 2, (a["box"][1] + a["box"][3]) / 2
    bx, by = (b["box"][0] + b["box"][2]) / 2, (b["box"][1] + b["box"][3]) / 2
    sep_x = max(b["box"][0] - a["box"][2], a["box"][0] - b["box"][2])  # > 0: disjoint along x
    sep_y = max(b["box"][1] - a["box"][3], a["box"][1] - b["box"][3])
    if sep_x >= gap and sep_x >= sep_y:
        words, ans = ("left", "right"), ("left" if ax < bx else "right")
        q = f"Is the {a['name']} on the left or right side of the {b['name']}?"
        opts = [f"The {a['name']} is on the {w} side of the {b['name']}." for w in words]
    elif sep_y >= gap:
        words, ans = ("above", "below"), ("above" if ay < by else "below")
        q = f"Is the {a['name']} above or below the {b['name']}?"
        opts = [f"The {a['name']} is {w} the {b['name']}." for w in words]
    else:
        return None
    order = [0, 1]
    rng.shuffle(order)
    return {"category": "relative_position", "question": q, "options": [opts[i] for i in order],
            "answer_idx": order.index(words.index(ans)),
            "objects": [GTObject(a["name"], [a["box"]]), GTObject(b["name"], [b["box"]])],
            "meta": {"gt_tokens": [a["tokens"], b["tokens"]], "answer": ans}}


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--raw", default="data/vg_raw")
    p.add_argument("--out", default="data/vg_needle")
    p.add_argument("--zip", default="images2.zip")
    p.add_argument("--max_pixels", type=int, default=256 * 32 * 32)
    p.add_argument("--min_tokens", type=float, default=0.25)
    p.add_argument("--max_tokens", type=float, default=4.0)
    p.add_argument("--min_px", type=int, default=12)
    p.add_argument("--rel_gap", type=float, default=0.08, help="minimum gap between the two boxes (fraction of the image)")
    p.add_argument("--n_train", type=int, default=4000)
    p.add_argument("--n_val", type=int, default=1000)
    p.add_argument("--rel_frac", type=float, default=0.4)
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    rng = random.Random(args.seed)

    def read_zip_json(name):
        z = zipfile.ZipFile(os.path.join(args.raw, name))
        return json.load(io.TextIOWrapper(z.open(z.namelist()[0]), encoding="utf-8"))

    images = {d["image_id"]: d for d in read_zip_json("image_data.json.zip")}
    attrs = read_zip_json("attributes.json.zip")
    zf = zipfile.ZipFile(os.path.join(args.raw, args.zip))
    members = {int(os.path.basename(n)[:-4]): n for n in zf.namelist() if n.endswith(".jpg")}
    print(f"{len(images)} images annotated, {len(members)} in {args.zip}")

    pool = {"train": {"direct_attributes": [], "relative_position": []}, "val": {"direct_attributes": [], "relative_position": []}}
    for rec in attrs:
        iid = rec["image_id"]
        img = images.get(iid)
        if iid not in members or img is None or not img.get("width") or not img.get("height"):
            continue
        c = candidates(img, rec.get("attributes", []), args)
        split = "val" if iid % 10 == 0 else "train"
        r = random.Random(f"{args.seed}-{iid}")
        if c["attr"]:
            pool[split]["direct_attributes"].append((iid, make_attr(img, r.choice(c["attr"]), r)))
        if len(c["all"]) >= 2:
            pairs = [(a, b) for a in c["all"] for b in c["all"] if a is not b]
            r.shuffle(pairs)
            for a, b in pairs[:6]:
                q = make_rel(img, a, b, r, args.rel_gap)
                if q:
                    pool[split]["relative_position"].append((iid, q))
                    break
    for sp in pool:
        print(sp, {k: len(v) for k, v in pool[sp].items()})

    os.makedirs(os.path.join(args.out, "images"), exist_ok=True)
    for sp, n in (("train", args.n_train), ("val", args.n_val)):
        n_rel = int(round(n * args.rel_frac))
        rows = []
        for cat, k in (("direct_attributes", n - n_rel), ("relative_position", n_rel)):
            cand = pool[sp][cat]
            if cat == "direct_attributes":  # balance the answer colours as far as the pool allows
                by = {}
                for x in cand:
                    by.setdefault(x[1]["meta"]["answer"], []).append(x)
                for v in by.values():
                    rng.shuffle(v)
                pick = []
                while len(pick) < k and any(by.values()):
                    for col in COLORS:
                        if by.get(col) and len(pick) < k:
                            pick.append(by[col].pop())
            else:
                rng.shuffle(cand)
                pick = cand[:k]
            rows += [(iid, q, cat) for iid, q in pick]
        with open(os.path.join(args.out, f"{sp}.jsonl"), "w") as f:
            for iid, q, cat in rows:
                rel = f"images/{iid}.jpg"
                dst = os.path.join(args.out, rel)
                if not os.path.exists(dst):
                    with open(dst, "wb") as g:
                        g.write(zf.read(members[iid]))
                img = images[iid]
                s = Sample(f"vg_{cat[:3]}_{iid}", cat, rel, q["question"], q["options"], q["answer_idx"], q["objects"],
                           (img["width"], img["height"]), q["meta"])
                f.write(json.dumps(s.to_json()) + "\n")
        ans = {}
        for _, q, _ in rows:
            ans[q["meta"]["answer"]] = ans.get(q["meta"]["answer"], 0) + 1
        print(f"{sp}: {len(rows)} questions -> {args.out}/{sp}.jsonl  answers {dict(sorted(ans.items(), key=lambda kv: -kv[1]))}")


if __name__ == "__main__":
    main()
