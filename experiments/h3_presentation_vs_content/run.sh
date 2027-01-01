#!/bin/bash
# H3: presentation against content in multi-paragraph input compression, scored by answer-distribution divergence.
# Inference only, resumable. Reuses H2's reference samples when they are copied into $RUN_DIR/ckpt.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 7B 14B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export H3_TINY=1; shift; fi
SIZES=${*:-7B 14B}
mkdir -p "$RUN_DIR/ckpt"
# Optional: H3_SRC_DIR=<an H2 run's ckpt folder> reuses its items, compressions and evaluations (full runs only).
if [ -n "${H3_SRC_DIR:-}" ] && [ "${H3_TINY:-0}" != "1" ]; then
  for f in "$H3_SRC_DIR"/items.json "$H3_SRC_DIR"/comp__*.json "$H3_SRC_DIR"/eval__Qwen2.5-7B-*.jsonl \
           "$H3_SRC_DIR"/eval__Qwen2.5-14B-*.jsonl; do
    [ -e "$RUN_DIR/ckpt/$(basename "$f")" ] || cp "$f" "$RUN_DIR/ckpt/"
  done
fi
python h3_bench.py data
python h3_bench.py compressall
for s in $SIZES; do
  python h3_bench.py evalall "Qwen/Qwen2.5-$s-Instruct"
  python h3_bench.py collect
done
