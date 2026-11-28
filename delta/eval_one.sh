#!/bin/bash
# eval_one.sh <out-name> <vstar|vg300> [eval_align.py args ...]   ->  outputs/align/<out-name>_<set>
#   delta/eval_one.sh attnloc vstar --locate_adapter outputs/lora/attn --conds crop_attn explicit
set -e
M=checkpoints/Qwen3-VL-8B-Instruct
N=$1; D=$2; shift 2
case $D in
  vstar) python scripts/eval_align.py --model $M --data_root data/vstar --out outputs/align/${N}_vstar "$@" ;;
  vg300) python scripts/eval_align.py --model $M --dataset data/vg_needle/val.jsonl --limit 300 --max_pixels 262144 --out outputs/align/${N}_vg300 "$@" ;;
  *) echo "unknown set $D"; exit 2 ;;
esac
