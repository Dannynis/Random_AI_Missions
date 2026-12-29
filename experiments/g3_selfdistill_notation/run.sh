#!/bin/bash
# G3: LoRA fine-tuning on each model's own correct GSM8K chain of thought, in words or reduced to its equations.
# Resumable: generations, adapters, optimiser state and evaluation shards are checkpointed under $RUN_DIR/ckpt.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 3B 7B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export G3_TINY=1; shift; fi
SIZES=${*:-1.5B 3B 7B}
python g3_sd.py data
for s in $SIZES; do
  m="Qwen/Qwen2.5-$s-Instruct"
  if [ "$s" = "14B" ]; then export G2_MICRO=${G2_MICRO:-4}; fi
  python g3_sd.py gen "$m"
  python g3_sd.py build "$m"
  python g3_sd.py sweep "$m"
done
python g3_sd.py collect
