#!/bin/bash
# G6: CODI-style latent reasoning (K continuous thoughts distilled from equation CoT) against equation-CoT SFT and
# answer-only SFT on the same GSM8k-Aug items; LoRA on Qwen2.5-Instruct. Resumable: adapters, projection, optimiser
# state and evaluation shards are checkpointed under $RUN_DIR/ckpt.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 3B 7B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export G6_TINY=1; shift; fi
SIZES=${*:-1.5B 3B 7B}
mkdir -p "$RUN_DIR/ckpt"
# Optional: G6_RESUME_DIR=<an earlier G6 run's ckpt folder> continues that run (copies what is not here yet).
if [ -n "${G6_RESUME_DIR:-}" ] && [ -d "$G6_RESUME_DIR" ]; then cp -rn "$G6_RESUME_DIR"/. "$RUN_DIR/ckpt/"; fi
python g6_codi.py data
for s in $SIZES; do
  case $s in 1.5B) mb=16 ;; 3B) mb=8 ;; *) mb=4 ;; esac
  if [ "${G6_TINY:-0}" = "1" ]; then mb=4; fi
  G6_MICRO=${G6_MICRO:-$mb} python g6_codi.py sweep "Qwen/Qwen2.5-$s-Instruct"
done
python g6_codi.py collect
