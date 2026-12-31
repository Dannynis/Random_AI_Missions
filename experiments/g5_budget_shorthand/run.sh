#!/bin/bash
# G5: LoRA fine-tuning on a model-written shorthand of each model's own verified CoT, under 40 % and 20 % character
# budgets, against the unchanged CoT on the same items. Resumable: generations, rewrites, adapters, optimiser state
# and evaluation shards are checkpointed under $RUN_DIR/ckpt.
# Optional: G5_SRC_DIR=<a G4 run's ckpt folder> reuses its generations and verified training sets (full runs only).
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 3B 7B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export G5_TINY=1; shift; fi
SIZES=${*:-1.5B 3B 7B}
mkdir -p "$RUN_DIR/ckpt"
if [ -n "${G5_SRC_DIR:-}" ] && [ "${G5_TINY:-0}" != "1" ]; then
  for f in "$G5_SRC_DIR"/gen__*.jsonl "$G5_SRC_DIR"/train__*.json "$G5_SRC_DIR"/train.json "$G5_SRC_DIR"/test.json; do
    [ -e "$RUN_DIR/ckpt/$(basename "$f")" ] || cp "$f" "$RUN_DIR/ckpt/"
  done
fi
python g5_shorthand.py data
for s in $SIZES; do
  m="Qwen/Qwen2.5-$s-Instruct"
  python g5_shorthand.py gen "$m"
  python g5_shorthand.py build "$m"
  python g5_shorthand.py rewrite "$m"
  python g5_shorthand.py build5 "$m"
done
for s in $SIZES; do
  m="Qwen/Qwen2.5-$s-Instruct"
  if [ "$s" = "14B" ]; then export G2_MICRO=${G2_MICRO:-4}; fi
  python g5_shorthand.py sweep "$m"
done
python g5_shorthand.py collect
