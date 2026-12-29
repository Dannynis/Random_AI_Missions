#!/bin/bash
# G2: LoRA fine-tuning on natural-language, equation-only and answer-only GSM8K traces, across model size.
# Resumable: adapters, optimiser state and evaluation shards are checkpointed under $RUN_DIR/ckpt.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 3B 7B     or  run.sh 14B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export G2_TINY=1; shift; fi
SIZES=${*:-1.5B 3B 7B 14B}
python g2_sft.py data
for s in $SIZES; do
  if [ "$s" = "14B" ]; then export G2_MICRO=${G2_MICRO:-4}; fi
  python g2_sft.py sweep "Qwen/Qwen2.5-$s-Instruct"
done
python g2_sft.py collect
