#!/bin/bash
# H4: compression against an order-marginal reference (answers pooled over several paragraph orders).
# Inference only, resumable. Reuses H3's items, compressions and original-order evaluations when they are copied
# into $RUN_DIR/ckpt.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 7B 14B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export H4_TINY=1; shift; fi
SIZES=${*:-7B 14B}
mkdir -p "$RUN_DIR/ckpt"
# Optional: H4_SRC_DIR=<an H3 run's ckpt folder> (full runs only).
if [ -n "${H4_SRC_DIR:-}" ] && [ "${H4_TINY:-0}" != "1" ]; then
  for f in "$H4_SRC_DIR"/items.json "$H4_SRC_DIR"/rr_scores.json "$H4_SRC_DIR"/comp__*.json \
           "$H4_SRC_DIR"/eval__Qwen2.5-*__orig__1.jsonl "$H4_SRC_DIR"/eval__Qwen2.5-*__rerank__*.jsonl \
           "$H4_SRC_DIR"/eval__Qwen2.5-*__extract__0.5.jsonl "$H4_SRC_DIR"/eval__Qwen2.5-*__randsent__0.5.jsonl; do
    if [ -e "$f" ] && [ ! -e "$RUN_DIR/ckpt/$(basename "$f")" ]; then cp "$f" "$RUN_DIR/ckpt/"; fi
  done
fi
python h4_bench.py prep
for s in $SIZES; do
  python h4_bench.py evalall "Qwen/Qwen2.5-$s-Instruct"
  python h4_bench.py collect
done
