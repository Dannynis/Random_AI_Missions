#!/bin/bash
# C1c: the shared corpus in the coder's weights (LoRA fine-tune) or in its context?
# Resumable: every epoch, adapter and scored arm is saved as it finishes and skipped when present.
# usage: run.sh [tiny]    (env: C1C_LMS, C1C_SEEDS, C1C_BIG_SEEDS, C1C_EPOCHS, C1C_BATCH, C1B_TOK_BUDGET)
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then
  export C1_TINY=1
  LMS=${C1C_LMS:-"Qwen/Qwen2.5-0.5B"}
  SEEDS=${C1C_SEEDS:-"0"}
else
  LMS=${C1C_LMS:-"Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B"}
  SEEDS=${C1C_SEEDS:-"0 1 2"}
fi
BIG_SEEDS=${C1C_BIG_SEEDS:-"0"}   # 14B: one fine-tuning seed (descriptive arm only)
python c1c_bench.py data
for m in $LMS; do
  S=$SEEDS; case "$m" in *14B*) S=$BIG_SEEDS;; esac
  for s in $S; do python c1c_bench.py train "$m" "$s"; done
  python c1c_bench.py bits "$m" $S
done
python c1c_bench.py collect
touch "$RUN_DIR/out/DONE"
