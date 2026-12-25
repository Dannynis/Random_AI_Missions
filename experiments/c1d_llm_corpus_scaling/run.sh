#!/bin/bash
# C1d: shared-corpus size against the tuned LLM coder's rate, 0.5B to 7B.
# Resumable: training saves a checkpoint at every dev check, and every finished adapter and scored arm is skipped.
# Ordered so that the runs the pre-stated criteria need come first (S1, S2, then S3), the descriptive ones last.
# usage: run.sh [tiny]    (env: C1B_TOK_BUDGET, C1C_BATCH)
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
S=Qwen/Qwen2.5-0.5B; M=Qwen/Qwen2.5-1.5B; B=Qwen/Qwen2.5-7B
if [ "${1:-}" = "tiny" ]; then
  export C1_TINY=1
  PLAN="$S:512:0 $S:2048:0 $S:2048:1"
else
  PLAN=""
  for n in 50000 500000; do for s in 0 1 2; do PLAN="$PLAN $B:$n:$s $S:$n:$s"; done; done   # S1, S2
  PLAN="$PLAN $B:0:0"                                                                       # S3
  for s in 0 1 2; do PLAN="$PLAN $B:5000:$s $S:5000:$s $S:0:$s"; done                     # S4
  for n in 5000 50000 500000 0; do PLAN="$PLAN $M:$n:0"; done
fi
python c1d_bench.py data
for job in $PLAN; do
  IFS=: read -r lm n s <<< "$job"
  python c1d_bench.py train "$lm" "$n" "$s"
done
for lm in $S $M $B; do
  if ls "$RUN_DIR"/ckpt/train__"${lm##*/}"__n*.json >/dev/null 2>&1; then python c1d_bench.py bits "$lm"; fi
done
python c1d_bench.py collect
