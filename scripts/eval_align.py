"""Alignment evaluation of one model (base or + LoRA adapter) on a boxed multiple-choice set (V*, VG-needle).

Per question, one attention pass gives the base answer and the object-name attention map (fixed layers,
all heads, sinks removed), from which
  looks_right   the peak of every question object's map lies on its GT box   (pointing, as in the midterm)
  energy        share of the map inside the GT box;  auroc;  the same for the answer position ("last")
Then the question is answered again under input-side conditions (--conds):
  base_hi        full image at base + crop tokens (equal-compute control for the crops)
  crop_attn      [image, zoomed crop of the attention-found region]      (self-grounded zoom)
  crop_gt        [image, zoomed crop of the GT region]                   (upper bound for the locator)
  gtonly_native  only the GT region, cut from the downsized model input and upsampled to the crop budget
                 (no search, no extra information)
  gtonly_zoom    only the GT region, cut from the original image at the same token count
                 (no search, real extra resolution)
  explicit       the model's own generated box for each object ("ground-then-zoom"): hit rate + crop_explicit
  explicit_hi    the same, but the box is generated from the image at --locate_pixels (search at high
                 resolution, answer at the normal budget + crop): hit rate + crop_explicit_hi
  base_x4        full image at --locate_pixels, no crop (the "just raise the resolution" baseline)
gtonly_native vs gtonly_zoom separates "cannot find it" from "cannot resolve it".

--adapter merges a LoRA into the model (it locates *and* answers). --locate_adapter keeps the LoRA switchable:
it is on while the model locates (attention maps, generated boxes) and off whenever an answer is read, so the
frozen base model answers from the regions the adapter found (locator and answerer decoupled).

    python scripts/eval_align.py --model checkpoints/Qwen3-VL-8B-Instruct --data_root data/vstar \
        --out outputs/align/base_vstar [--adapter outputs/lora/attn]
Outputs: per_sample.jsonl (resumable), summary.json
"""

import json
import os
import re
import sys
from contextlib import nullcontext

import numpy as np
import torch
from PIL import Image
from scipy.stats import fisher_exact
from tqdm import tqdm

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from rq1grounding import geometry as G  # noqa: E402
from rq1grounding.cli import append_jsonl, common_parser, load_samples, nanmean, read_jsonl, setup, to_jsonable  # noqa: E402
from rq1grounding.cues import GROUND_PROMPT, crop_cue  # noqa: E402
from rq1grounding.grounding import auroc_rows, map_metrics, map_to_box, peak_point, pointing_rows, record_attention  # noqa: E402
from rq1grounding.model import answer_from_logits, build_inputs, forward, prepare, resize_to_budget, token_factor  # noqa: E402

DEFAULT_LAYERS = [13, 15, 16, 17, 18, 19, 20, 21, 22]  # midterm L* (top 25% of layers by AUROC on V*)
CONDS = ("base_hi", "crop_attn", "crop_gt", "gtonly_native", "gtonly_zoom", "explicit", "explicit_hi", "base_x4")


def load_adapter(model, path: str):
    from peft import PeftModel

    model = PeftModel.from_pretrained(model, path).merge_and_unload().eval()
    model.requires_grad_(False)
    return model


def layer_maps(A: torch.Tensor, sinks: np.ndarray) -> np.ndarray:
    """[layers, heads, n] -> head-averaged, sink-free, row-normalised [layers, n]."""
    M = A.float().mean(1).numpy().astype(np.float64)
    if (~sinks).any():
        M[:, sinks] = 0.0
    return M / M.sum(-1, keepdims=True).clip(1e-12)


def load_locator(model, path: str):
    """LoRA kept un-merged: active by default (locating), switched off inside `answering(peft)`."""
    from peft import PeftModel

    peft = PeftModel.from_pretrained(model, path).eval()
    peft.requires_grad_(False)
    return peft


def answering(peft):
    return peft.disable_adapter() if peft is not None else nullcontext()


def ans(model, prep, peft=None) -> dict:
    with answering(peft):
        logits = forward(model, prep).logits
    return {**answer_from_logits(logits, prep), "tokens": int(sum(sp.grid_h * sp.grid_w for sp in prep.spans))}


@torch.no_grad()
def explicit_box(model, processor, image: Image.Image, name: str, max_new_tokens: int = 48):
    """The model's own generated box for `name` (Qwen3-VL grounding output, relative 0-1000 xyxy)."""
    inputs, _ = build_inputs(model, processor, [image], GROUND_PROMPT.format(name=name))
    out = model.generate(**inputs, max_new_tokens=max_new_tokens, do_sample=False)
    text = processor.tokenizer.decode(out[0, inputs["input_ids"].shape[1]:], skip_special_tokens=True)
    m = re.search(r"\[\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*,\s*(-?\d+(?:\.\d+)?)\s*\]", text)
    return (G.from_qwen([float(v) for v in m.groups()]) if m else None), text


def evaluate(model, processor, s, args, layers, peft=None) -> dict:
    orig = Image.open(s.image_path).convert("RGB")
    prep = prepare(model, processor, s, args.max_pixels, args.min_pixels, image=orig)
    am = record_attention(model, prep, args.sink_k)
    row = {"qid": s.qid, "category": s.category, "answer": s.answer_idx, "grid": [prep.grid_h, prep.grid_w],
           "objects": [], "results": {}}
    if not torch.isfinite(am.logits[0, -1]).all():
        row["error"] = "non-finite logits"
        return row
    row["results"]["base"] = {**answer_from_logits(am.logits, prep), "tokens": prep.n_img}
    if peft is not None:  # the attention pass ran with the locator LoRA; the answer comes from the base model
        row["results"]["locator"] = row["results"]["base"]
        row["results"]["base"] = ans(model, prep, peft)
    regions, last = [], am.maps.get("last")
    for k, o in enumerate(s.objects):
        cov = prep.object_cov(k)
        info = {"name": o.name, "boxes": o.boxes, "gt_tokens": float(cov.sum()), "gt_cells": int((cov > 0).sum())}
        A = am.maps.get(f"object:{k}")
        if A is None:  # the object's name is not in the question text
            regions.append([])
            row["objects"].append(info)
            continue
        M = layer_maps(A, am.sinks)
        m = M[layers].mean(0)
        m /= max(m.sum(), 1e-12)
        info.update(map_metrics(m, cov))
        info["peak"] = peak_point(m, prep.grid_h, prep.grid_w)
        info["layer_pointing"] = pointing_rows(M, cov > 0)
        info["layer_auroc"] = auroc_rows(M, cov > 0)
        box = map_to_box(m, prep.grid_h, prep.grid_w, args.box_threshold)
        info["region"] = box
        info["region_quality"] = G.match(box, o.boxes)
        if last is not None:  # the answer position's attention against the same object
            ml = layer_maps(last, am.sinks)[layers].mean(0)
            info["last"] = map_metrics(ml / max(ml.sum(), 1e-12), cov)
        regions.append([box])
        row["objects"].append(info)
    scored = [o for o in row["objects"] if "pointing" in o]
    row["looks_right"] = bool(scored) and len(scored) == len(s.objects) and all(o["pointing"] > 0 for o in scored)
    row["auroc"] = nanmean([o["auroc"] for o in scored]) if scored else None
    row["energy"] = nanmean([o["energy"] for o in scored]) if scored else None
    row["last_looks_right"] = bool(scored) and all(o.get("last", {}).get("pointing", 0) > 0 for o in scored)

    gt = [list(o.boxes) for o in s.objects]
    factor = token_factor(model)
    res = row["results"]
    big = 10 ** 9

    def with_crop(boxes):
        crop, prefix, _ = crop_cue(model, orig, s, boxes, args.crop_pixels, args.crop_margin, args.crop_min_side)
        if crop is None:
            return {**res["base"], "no_region": True}
        return ans(model, prepare(model, processor, s, args.max_pixels, args.min_pixels, image=prep.image,
                                  prefix=prefix, extra_images=[crop]), peft)

    if "base_hi" in args.conds:
        b = args.max_pixels + args.crop_pixels
        res["base_hi"] = ans(model, prepare(model, processor, s, b, b, image=orig), peft)
    if "crop_attn" in args.conds:
        res["crop_attn"] = with_crop(regions)
    if "crop_gt" in args.conds:
        res["crop_gt"] = with_crop(gt)
    if "gtonly_native" in args.conds or "gtonly_zoom" in args.conds:
        W, H = orig.size
        box = G.expand(G.union_box(s.boxes), W, H, args.crop_margin, args.crop_min_side)
        if "gtonly_native" in args.conds:  # the pixels the model saw inside the full image, upsampled to the
            # same token count as gtonly_zoom: the two differ only in real resolution
            c = prep.image.crop(G.to_px(box, *prep.image.size))
            c = resize_to_budget(c, args.crop_pixels, args.crop_pixels, factor)
            res["gtonly_native"] = ans(model, prepare(model, processor, s, big, 1, image=c), peft)
        if "gtonly_zoom" in args.conds:
            c = resize_to_budget(orig.crop(G.to_px(box, W, H)), args.crop_pixels, args.crop_pixels, factor)
            res["gtonly_zoom"] = ans(model, prepare(model, processor, s, big, 1, image=c), peft)
    if "explicit" in args.conds:
        ex = []
        for o, info in zip(s.objects, row["objects"]):
            b, text = explicit_box(model, processor, prep.image, o.name)
            info["explicit"] = {"box": b, "text": text[:200], **G.match(b, o.boxes)}
            ex.append([b] if b else [])
        row["explicit_hit"] = all(o["explicit"]["center_hit"] for o in row["objects"])
        res["crop_explicit"] = with_crop(ex)
    if "explicit_hi" in args.conds or "base_x4" in args.conds:
        lo = args.locate_pixels if args.locate_upsample else args.min_pixels  # upsample small images to the budget
        hi = resize_to_budget(orig, args.locate_pixels, lo, factor)
        if "base_x4" in args.conds:
            res["base_x4"] = ans(model, prepare(model, processor, s, args.locate_pixels, lo, image=orig), peft)
        if "explicit_hi" in args.conds:
            ex = []
            for o, info in zip(s.objects, row["objects"]):
                b, text = explicit_box(model, processor, hi, o.name)
                info["explicit_hi"] = {"box": b, "text": text[:200], **G.match(b, o.boxes)}
                ex.append([b] if b else [])
            row["explicit_hi_hit"] = all(o["explicit_hi"]["center_hit"] for o in row["objects"])
            row["locate_tokens"] = int(hi.size[0] * hi.size[1] // (factor * factor))
            res["crop_explicit_hi"] = with_crop(ex)
    return row


def wilson(k: int, n: int, z: float = 1.96) -> dict:
    if n == 0:
        return {"acc": None, "ci": [None, None], "n": 0}
    p = k / n
    c = (p + z * z / (2 * n)) / (1 + z * z / n)
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return {"acc": p, "ci": [max(0.0, c - h), min(1.0, c + h)], "n": n}


def summarize(rows: list, conds: list) -> dict:
    def acc(rs, key="base"):
        rs = [r for r in rs if key in r["results"]]
        return wilson(sum(r["results"][key]["correct"] for r in rs), len(rs))

    def block(rs):
        on, off = [r for r in rs if r["looks_right"]], [r for r in rs if not r["looks_right"]]
        t = [[sum(r["results"]["base"]["correct"] for r in g), sum(not r["results"]["base"]["correct"] for r in g)] for g in (on, off)]
        out = {"n": len(rs), "looks_right_rate": len(on) / max(len(rs), 1), "energy": nanmean([r["energy"] for r in rs]),
               "auroc": nanmean([r["auroc"] for r in rs]),
               "last_looks_right_rate": nanmean([r["last_looks_right"] for r in rs]),
               "acc_if_looks_right": acc(on), "acc_if_elsewhere": acc(off),
               "fisher_p": float(fisher_exact(t)[1]) if rs else None, "acc": {}}
        keys = ["base"] + sorted({k for r in rs for k in r["results"]} - {"base"})
        for k in keys:
            out["acc"][k] = {"all": acc(rs, k), "looks_right": acc(on, k), "elsewhere": acc(off, k),
                             "tokens": nanmean([r["results"][k]["tokens"] for r in rs if k in r["results"]])}
        if any("explicit_hit" in r for r in rs):
            out["explicit_hit_rate"] = nanmean([r["explicit_hit"] for r in rs if "explicit_hit" in r])
            out["explicit_iou"] = nanmean([o["explicit"]["iou"] for r in rs for o in r["objects"] if "explicit" in o])
        if any("explicit_hi_hit" in r for r in rs):
            out["explicit_hi_hit_rate"] = nanmean([r["explicit_hi_hit"] for r in rs if "explicit_hi_hit" in r])
        out["attn_region_center_hit"] = nanmean([o["region_quality"]["center_hit"] for r in rs for o in r["objects"]
                                                 if "region_quality" in o])
        return out

    ok = [r for r in rows if "error" not in r and "looks_right" in r]
    return {"n_rows": len(rows), "n_scored": len(ok), "all": block(ok),
            **{c: block([r for r in ok if r["category"] == c]) for c in sorted({r["category"] for r in ok})}}


def main():
    p = common_parser(__doc__)
    p.add_argument("--adapter", default=None, help="LoRA adapter directory (merged into the model)")
    p.add_argument("--locate_adapter", default=None, help="LoRA used only to locate; the base model answers")
    p.add_argument("--locate_pixels", type=int, default=4096 * 32 * 32, help="pixel budget of explicit_hi / base_x4")
    p.add_argument("--locate_upsample", action="store_true",
                   help="explicit_hi / base_x4: upsample images smaller than --locate_pixels to that budget (more tokens, no new detail)")
    p.add_argument("--layers", type=int, nargs="*", default=DEFAULT_LAYERS)
    p.add_argument("--conds", nargs="*", default=["base_hi", "crop_attn", "crop_gt"], choices=CONDS)
    p.add_argument("--box_threshold", type=float, default=0.5)
    p.add_argument("--crop_pixels", type=int, default=256 * 32 * 32)
    p.add_argument("--crop_margin", type=float, default=0.5)
    p.add_argument("--crop_min_side", type=float, default=0.15)
    p.add_argument("--sink_k", type=float, default=5.0)
    args = p.parse_args()
    samples = load_samples(args)
    model, processor = setup(args)
    if args.adapter:
        model = load_adapter(model, args.adapter)
        print(f"merged adapter {args.adapter}")
    peft = load_locator(model, args.locate_adapter) if args.locate_adapter else None
    out_file = os.path.join(args.out, "per_sample.jsonl")
    done = {r["qid"]: r for r in read_jsonl(out_file)}
    rows = []
    for s in tqdm(samples, desc=os.path.basename(args.out.rstrip("/")), mininterval=20):
        if s.qid not in done:
            done[s.qid] = to_jsonable(evaluate(model, processor, s, args, args.layers, peft))
            append_jsonl(out_file, done[s.qid])
        rows.append(done[s.qid])
    S = summarize(rows, args.conds)
    S["layers"] = args.layers
    lp = [o["layer_auroc"] for r in rows for o in r.get("objects", []) if "layer_auroc" in o]
    if lp:
        S["layer_auroc"] = [nanmean(c) for c in np.array(lp, dtype=float).T]
        S["layer_pointing"] = [nanmean(c) for c in np.array([o["layer_pointing"] for r in rows for o in r.get("objects", [])
                                                             if "layer_pointing" in o], dtype=float).T]
    json.dump(to_jsonable(S), open(os.path.join(args.out, "summary.json"), "w"), indent=2)
    for g in [k for k in S if isinstance(S[k], dict) and "acc" in S[k]]:
        b = S[g]
        line = "  ".join(f"{k} {v['all']['acc']:.3f}" for k, v in b["acc"].items() if v["all"]["acc"] is not None)
        ex = f"  explicit_hit {b['explicit_hit_rate']:.3f}" if "explicit_hit_rate" in b else ""
        ex += f"  explicit_hi_hit {b['explicit_hi_hit_rate']:.3f}" if "explicit_hi_hit_rate" in b else ""
        print(f"{g:>18} n={b['n']} looks_right {b['looks_right_rate']:.3f} energy {b['energy']:.3f}{ex} | {line}")


if __name__ == "__main__":
    main()
