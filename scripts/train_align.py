"""Lightweight alignment training: a LoRA on the LLM's attention projections, trained on VG-needle.

Losses (--loss):
  attn   grounding loss only, no answer labels: the attention of each object-name token group onto the
         image (probe layers, all heads, renormalised over the image tokens) should put its mass on that
         object's GT cells:   L_attn = -log sum_{j in GT} A(j)
         This changes *where the model looks* and nothing else is supervised -> an interventional test of
         "looking right causes answering right".
  qa     answer loss only (cross-entropy of the option letter): the ordinary fine-tuning baseline
  both   L_qa + --attn_weight * L_attn
  ground explicit grounding: generate the object's box in Qwen3-VL's native JSON format (LM loss on the
         answer tokens), i.e. fine-tune the model's own locator on small objects
  ground+attn  alternate ground and attn examples (one LoRA for both the explicit and the implicit locator)
The vision tower and all base weights stay frozen; batch size 1 with gradient accumulation.

    python scripts/train_align.py --model checkpoints/Qwen3-VL-8B-Instruct --train data/vg_needle/train.jsonl \
        --loss attn --out outputs/lora/attn
Outputs: adapter (peft), train_log.jsonl, args.json
"""

import argparse
import json
import math
import os
import random
import sys
import time

import numpy as np
import torch

sys.path.insert(0, os.path.join(os.path.dirname(__file__), ".."))
from PIL import Image  # noqa: E402

from rq1grounding.attention import _TextAttentionPatch  # noqa: E402
from rq1grounding.cues import GROUND_PROMPT, ground_target  # noqa: E402
from rq1grounding.data import load_jsonl  # noqa: E402
from rq1grounding.model import load_model, prepare, resize_to_budget, token_factor  # noqa: E402

DEFAULT_LAYERS = [13, 15, 16, 17, 18, 19, 20, 21, 22]


class GradAttention(_TextAttentionPatch):
    """Differentiable attention rows of `qpos` onto `keys` in the chosen layers: rows[layer] = [heads, Q, n_keys]."""

    def __init__(self, model, layers, qpos, keys):
        super().__init__(model)
        self.layers, self.qpos, self.keys = set(layers), qpos, keys
        self.rows = {}

    def on_layer(self, layer_idx, q, k, v, scaling, out):
        if layer_idx in self.layers:
            with torch.autocast("cuda", enabled=False):
                self.rows[layer_idx] = self._rows(q, k, self.qpos.to(q.device), scaling)[:, :, self.keys.to(q.device)]
        return out


def attention_loss(rows: dict, groups: list, eps: float = 1e-6):
    """groups: [(query columns, GT mask over the image tokens)]. Returns (loss, share of groups whose peak is on GT)."""
    losses, hits = [], []
    for cols, mask in groups:
        maps = []
        for p in rows.values():
            m = p[:, cols].mean((0, 1))  # heads and name tokens averaged -> [n_img]
            maps.append(m / m.sum().clamp_min(1e-12))
        m = torch.stack(maps).mean(0)
        losses.append(-torch.log(m[mask].sum() + eps))
        hits.append(bool(mask[m.argmax()]))
    return torch.stack(losses).mean(), float(np.mean(hits))


def ground_inputs(model, processor, s, rng, args):
    """Teacher-forced grounding example for one random question object: (inputs, labels)."""
    o = rng.choice([o for o in s.objects if o.boxes])
    img = resize_to_budget(Image.open(s.image_path).convert("RGB"), args.max_pixels, args.min_pixels, token_factor(model))
    target = ground_target(o.name, o.boxes[0]) + "<|im_end|>"
    content = [{"type": "image"}, {"type": "text", "text": GROUND_PROMPT.format(name=o.name)}]
    text = processor.apply_chat_template([{"role": "user", "content": content}], tokenize=False, add_generation_prompt=True)
    inputs = processor(text=[text + target], images=[img], return_tensors="pt").to(model.device)
    t_ids = processor.tokenizer.encode(target, add_special_tokens=False)
    assert inputs["input_ids"][0, -len(t_ids):].tolist() == t_ids, "target tokens are not a suffix of the input"
    labels = inputs["input_ids"].clone()
    labels[:, :-len(t_ids)] = -100
    return inputs, labels


def main():
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("--model", required=True)
    p.add_argument("--train", required=True)
    p.add_argument("--out", required=True)
    p.add_argument("--loss", default="attn", choices=["attn", "qa", "both", "ground", "ground+attn"])
    p.add_argument("--attn_weight", type=float, default=1.0)
    p.add_argument("--attn_last", action="store_true", help="also supervise the answer position's attention (union of GT boxes)")
    p.add_argument("--layers", type=int, nargs="*", default=DEFAULT_LAYERS, help="layers whose attention is supervised")
    p.add_argument("--lora_targets", default="qkvo", help="subset of q,k,v,o: which attention projections get a LoRA")
    p.add_argument("--lora_r", type=int, default=16)
    p.add_argument("--lora_alpha", type=int, default=32)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--epochs", type=float, default=1.0)
    p.add_argument("--accum", type=int, default=8)
    p.add_argument("--limit", type=int, default=None)
    p.add_argument("--max_pixels", type=int, default=256 * 32 * 32)
    p.add_argument("--min_pixels", type=int, default=64 * 32 * 32)
    p.add_argument("--dtype", default="bfloat16")
    p.add_argument("--seed", type=int, default=0)
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    json.dump(vars(args), open(os.path.join(args.out, "args.json"), "w"), indent=2)
    random.seed(args.seed)
    torch.manual_seed(args.seed)

    from peft import LoraConfig, get_peft_model

    base, processor = load_model(args.model, dtype=args.dtype)
    proj = "|".join(f"{c}_proj" for c in args.lora_targets)
    cfg = LoraConfig(r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=0.05, bias="none",
                     target_modules=rf".*language_model\.layers\.\d+\.self_attn\.({proj})")
    peft_model = get_peft_model(base, cfg)
    peft_model.print_trainable_parameters()
    params = [q for q in peft_model.parameters() if q.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)

    samples = [s for s in load_jsonl(args.train, limit=None) if s.has_gt][: args.limit]
    n_steps = int(len(samples) * args.epochs)
    n_updates = max(1, n_steps // args.accum)
    warm = max(1, int(0.05 * n_updates))
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda u: min(1.0, (u + 1) / warm) * 0.5 * (1 + math.cos(math.pi * min(u, n_updates) / n_updates)))
    order = []
    while len(order) < n_steps:
        idx = list(range(len(samples)))
        random.shuffle(idx)
        order += idx
    order = order[:n_steps]
    print(f"{len(samples)} questions, {n_steps} steps, {n_updates} updates, loss={args.loss}, layers={args.layers}")

    log, run, t0 = open(os.path.join(args.out, "train_log.jsonl"), "w"), {}, time.time()
    rng = random.Random(args.seed + 1)

    def run_step(prep, s):
        groups, qpos = [], []
        img_n = prep.n_img
        for k in range(len(s.objects)):
            if prep.object_pos[k]:
                cols = list(range(len(qpos), len(qpos) + len(prep.object_pos[k])))
                qpos += prep.object_pos[k]
                groups.append((cols, torch.from_numpy(prep.object_cov(k) > 0)))
        if args.attn_last and groups:
            groups.append(([len(qpos)], torch.from_numpy(prep.gt_cov() > 0)))
            qpos.append(prep.answer_pos)
        use_attn = args.loss in ("attn", "both", "ground+attn") and bool(groups)
        with GradAttention(base, args.layers if groups else [], torch.tensor(qpos, dtype=torch.long), prep.image_pos) as rec, \
                torch.autocast("cuda", dtype=torch.bfloat16):
            out = base(**prep.inputs, use_cache=False, logits_to_keep=1)
        logits = out.logits[0, -1].float()
        l_qa = torch.nn.functional.cross_entropy(logits[None], torch.tensor([prep.letter_ids[s.answer_idx]], device=logits.device))
        stats = {"qa": float(l_qa), "acc": float(int(logits[prep.letter_ids].argmax()) == s.answer_idx)}
        loss = l_qa if args.loss in ("qa", "both") else 0.0
        if groups:
            dev = next(iter(rec.rows.values())).device
            l_at, hit = attention_loss(rec.rows, [(c, m.to(dev)) for c, m in groups])
            stats.update({"attn": float(l_at), "point": hit})
            if use_attn:
                loss = loss + (args.attn_weight if args.loss == "both" else 1.0) * l_at.to(logits.device)
        if torch.is_tensor(loss) and loss.requires_grad and torch.isfinite(loss):
            (loss / args.accum).backward()
        for k, v in stats.items():
            run.setdefault(k, []).append(v)

    peft_model.train()
    opt.zero_grad(set_to_none=True)
    for step, i in enumerate(order, 1):
        s = samples[i]
        if args.loss == "ground" or (args.loss == "ground+attn" and step % 2 == 0):
            inputs, labels = ground_inputs(base, processor, s, rng, args)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                out = base(**inputs, labels=labels, use_cache=False)
            if torch.isfinite(out.loss):
                (out.loss.float() / args.accum).backward()
            run.setdefault("ground", []).append(float(out.loss))
            prep = None
        else:
            with torch.no_grad():
                prep = prepare(base, processor, s, args.max_pixels, args.min_pixels)
        if prep is not None:
            run_step(prep, s)
        if step % args.accum == 0 or step == n_steps:
            torch.nn.utils.clip_grad_norm_(params, 1.0)
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
        if step % 100 == 0 or step == n_steps:
            rec_ = {"step": step, "lr": sched.get_last_lr()[0], "sec": round(time.time() - t0), **{k: float(np.mean(v)) for k, v in run.items()}}
            log.write(json.dumps(rec_) + "\n")
            log.flush()
            print(rec_, flush=True)
            run = {}
        if step % 2000 == 0:
            peft_model.save_pretrained(args.out)
    peft_model.save_pretrained(args.out)
    print(f"saved adapter -> {args.out}")


if __name__ == "__main__":
    main()
