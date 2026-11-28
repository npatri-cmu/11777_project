#!/bin/bash
# eval_adapter.sh <name>: V* (191) and a 300-question VG-needle val subset for outputs/lora/<name> ("base" = no adapter)
set -e
M=checkpoints/Qwen3-VL-8B-Instruct
N=$1; shift
A=(); [[ $N != base ]] && A=(--adapter outputs/lora/$N)
python scripts/eval_align.py --model $M --data_root data/vstar --conds crop_attn explicit "${A[@]}" --out outputs/align/${N}_vstar "$@"
python scripts/eval_align.py --model $M --dataset data/vg_needle/val.jsonl --limit 300 --max_pixels 262144 --conds crop_attn explicit "${A[@]}" --out outputs/align/${N}_vg300 "$@"
