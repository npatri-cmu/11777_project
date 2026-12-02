"""Copy the small, paper-relevant experiment outputs into results/ so they can be versioned (no GPU).

    python scripts/export_results.py            # reads outputs/ and data/vg_needle, writes results/

Copied: per-run args/summary/per-question records of eval_align.py, LoRA configs and training logs
(not the 60 MB adapter weights), the midterm attention-vs-accuracy run, and the VG-needle splits
(question files only, images come from Visual Genome).
Written: results/accuracy_table.csv (one row per run x condition, with 95% CI and per-category accuracy)
and results/analysis/*.txt (output of analyze_align.py, including paired McNemar tests).
"""

import csv
import json
import os
import shutil
import subprocess
import sys

SRC, DST = "outputs", "results"
VSTAR_RUNS = ["base_vstar", "basehi2k_vstar", "basehi_vstar", "groundloc_vstar", "attn_vstar", "attnloc_vstar",
              "qa_vstar"]
VG_RUNS = ["base_vg300", "basehiup_vg300", "groundloc_vg300", "attn_vg300", "qa_vg300"]
OTHER_RUNS = ["base_vg"]


def copy(src, dst, names):
    os.makedirs(dst, exist_ok=True)
    for n in names:
        if os.path.exists(f"{src}/{n}"):
            shutil.copy2(f"{src}/{n}", f"{dst}/{n}")


def acc_rows():
    rows = []
    for run in VSTAR_RUNS + VG_RUNS + OTHER_RUNS:
        s = json.load(open(f"{SRC}/align/{run}/summary.json"))
        a = json.load(open(f"{SRC}/align/{run}/args.json"))
        for cond, v in s["all"]["acc"].items():
            r = v["all"]
            row = dict(run=run, dataset=a["dataset"], condition=cond, acc=round(100 * r["acc"], 1),
                       ci_lo=round(100 * r["ci"][0], 1), ci_hi=round(100 * r["ci"][1], 1), n=r["n"],
                       answer_tokens=round(v.get("tokens", 0)) or "",
                       adapter=a.get("adapter") or "", locate_adapter=a.get("locate_adapter") or "",
                       max_pixels=a["max_pixels"], locate_pixels=a.get("locate_pixels") or "",
                       looks_right_rate=round(100 * s["all"]["looks_right_rate"], 1))
            for cat in ("direct_attributes", "relative_position"):
                c = s.get(cat, {}).get("acc", {}).get(cond, {}).get("all")
                row[f"acc_{cat}"] = round(100 * c["acc"], 1) if c else ""
            for k, val in s["all"].items():
                if k.endswith("hit_rate") and cond.endswith(k[: -len("_hit_rate")]):
                    row["box_hit_rate"] = round(100 * val, 1)
            rows.append(row)
    return rows


def main():
    if not os.path.isdir(f"{SRC}/align"):
        sys.exit(f"no {SRC}/align here; run from the repo root on Delta")
    for run in VSTAR_RUNS + VG_RUNS + OTHER_RUNS:
        copy(f"{SRC}/align/{run}", f"{DST}/align/{run}", ["args.json", "summary.json", "per_sample.jsonl"])
    for name in ("attn", "ground", "qa"):
        copy(f"{SRC}/lora/{name}", f"{DST}/lora/{name}", ["args.json", "adapter_config.json", "train_log.jsonl"])
    copy(f"{SRC}/attention_vs_accuracy", f"{DST}/attention_vs_accuracy",
         ["args.json", "summary.json", "per_sample.jsonl", "accuracy_vs_attention.png", "layers.png"])
    copy("data/vg_needle", f"{DST}/vg_needle", ["train.jsonl", "val.jsonl"])

    rows = acc_rows()
    cols = list(dict.fromkeys(k for r in rows for k in r))
    with open(f"{DST}/accuracy_table.csv", "w", newline="") as f:
        w = csv.DictWriter(f, fieldnames=cols)
        w.writeheader()
        w.writerows(rows)

    os.makedirs(f"{DST}/analysis", exist_ok=True)
    for tag, runs in (("vstar", VSTAR_RUNS), ("vg300", VG_RUNS)):
        dirs = [f"{DST}/align/{r}" for r in runs]
        for brief in (True, False):
            out = subprocess.run([sys.executable, "scripts/analyze_align.py", *dirs] + (["--brief"] if brief else []),
                                 capture_output=True, text=True, check=True).stdout
            with open(f"{DST}/analysis/{tag}_{'brief' if brief else 'full'}.txt", "w") as f:
                f.write(out)
    print(f"wrote {DST}/ ({len(rows)} table rows)")


if __name__ == "__main__":
    main()
