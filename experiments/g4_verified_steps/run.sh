#!/bin/bash
# G4: LoRA fine-tuning on each model's own VERIFIED correct CoT: full words, equation sentences only, or equations only.
# Resumable: generations, adapters, optimiser state and evaluation shards are checkpointed under $RUN_DIR/ckpt.
# Optional: G4_GEN_DIR=<a G3 run's ckpt folder> reuses its base-model generations (full runs only).
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 3B 7B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export G4_TINY=1; shift; fi
SIZES=${*:-1.5B 3B 7B}
mkdir -p "$RUN_DIR/ckpt"
if [ -n "${G4_GEN_DIR:-}" ] && [ "${G4_TINY:-0}" != "1" ]; then
  for f in "$G4_GEN_DIR"/gen__*.jsonl; do [ -e "$RUN_DIR/ckpt/$(basename "$f")" ] || cp "$f" "$RUN_DIR/ckpt/"; done
fi
python g4_steps.py data
for s in $SIZES; do
  m="Qwen/Qwen2.5-$s-Instruct"
  if [ "$s" = "14B" ]; then export G2_MICRO=${G2_MICRO:-4}; fi
  python g4_steps.py gen "$m"
  python g4_steps.py build "$m"
  python g4_steps.py sweep "$m"
done
python g4_steps.py collect
