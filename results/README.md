# Idea-1 experiment results (for writing the paper)

Model: Qwen3-VL-8B-Instruct (bf16), frozen unless a LoRA is named. Main test set: V* Bench, 191 multiple-choice
questions (115 color, 76 relative position). Secondary: VG-needle, small-object questions built from Visual Genome
(train 4,000 / val 1,000; "vg300" = first 300 val questions). Full write-up (Chinese): [docs/ALIGN_REPORT.md](../docs/ALIGN_REPORT.md).

**Start here:** [analysis/key_numbers.md](analysis/key_numbers.md) has every headline number of the report and
poster, the paired tests (McNemar + bootstrap CI) and the size/category breakdowns, regenerated from the files below.

## Layout

| Path | Contents |
|---|---|
| `accuracy_table.csv` | One row per run x condition: accuracy, 95% CI, n, mean answer tokens, per-category accuracy, settings |
| `analysis/key_numbers.md` | Paper numbers, from `python scripts/paper_stats.py` |
| `analysis/{vstar,vg300}_{brief,full}.txt` | Output of `scripts/analyze_align.py` (2x2 tables, size control, run-vs-base tests) |
| `align/<run>/per_sample.jsonl` | Per question: objects, GT boxes and sizes, attention stats, every condition's prediction and correctness, predicted boxes and hit flags |
| `align/<run>/{args,summary}.json` | Exact settings of the run; aggregate statistics |
| `lora/{attn,ground,qa}/` | LoRA settings, PEFT config and training loss log (the 60 MB weights stay on Delta: `/work/hdd/bjvi/xwang93/11777/outputs/lora`) |
| `vg_needle/{train,val}.jsonl` | VG-needle questions and boxes (images come from Visual Genome) |
| `attention_vs_accuracy/` | Midterm run: attention-on-object vs accuracy |

## Runs (`align/`)

| Run | What changes | Conditions inside |
|---|---|---|
| `base_vstar` | Frozen model, 1k-token answer image | `base`, `base_hi` (+256 tokens), `crop_attn`, `crop_explicit` (own box at 1k), `crop_gt`, `gtonly_native`, `gtonly_zoom` |
| `basehi2k_vstar` | Locate at ~2k tokens (**main method**) | `base_x4` (direct answer at ~2k), `crop_explicit_hi` |
| `basehi_vstar` | Locate at ~3.3k tokens | `base_x4` (direct answer at ~3.3k), `crop_explicit_hi` |
| `groundloc_vstar` | Grounding LoRA used only as locator | `locator`, `crop_explicit`, `crop_explicit_hi` |
| `attn_vstar` | Attention LoRA answers | `base`, `crop_attn`, `crop_explicit` |
| `attnloc_vstar` | Attention LoRA used only as locator | `locator`, `crop_attn`, `crop_explicit` |
| `qa_vstar` | Answer LoRA answers | `base`, `crop_explicit_hi` |
| `*_vg300`, `base_vg` | Same on VG-needle val | see `accuracy_table.csv` |

Condition names: `base` = direct answer at 1k tokens; `crop_*` = 1k image plus a 256-token crop of the region
given by attention (`attn`), the model's own box at 1k (`explicit`), its box at high resolution (`explicit_hi`)
or the ground truth (`gt`); `gtonly_*` = only the GT region, at the same 1k-token pixels (`native`) or re-cropped
from the original (`zoom`); `locator` = direct answer by the LoRA model whose boxes were used.

## Notes

- `base` accuracy is 71.2% in `base_vstar`/`basehi2k_vstar` and 71.7% in the other V* runs (one question flips
  between runs); the paper uses `base_vstar:base` = 71.2% as the baseline for all comparisons.
- Bootstrap CIs use seed 0 and can differ by a few tenths of a point from the report, which used another resampling.
- To regenerate this folder on Delta: `source delta/env.sh && python scripts/export_results.py && python scripts/paper_stats.py > results/analysis/key_numbers.md`.
