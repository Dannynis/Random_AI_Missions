#!/bin/bash
# H1: input compression at equal effect (behaviour equivalence), Qwen2.5-Instruct 1.5B / 7B / 14B.
# Resumable: every compressed set and every evaluation shard is skipped once written.
# usage: run.sh [tiny] [model-size ...]
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export H1_TINY=1; shift; fi
SIZES=${*:-1.5B 7B 14B}
CONDS="randdel:0.1 randdel:0.2 randdel:0.35 lingua2:0.1 lingua2:0.2 lingua2:0.35 rewrite:0.1 rewrite:0.2 rewrite:0.35 tokswap:0 null:0"
python h1_bench.py data
for c in $CONDS; do IFS=: read -r m r <<< "$c"; python h1_bench.py compress "$m" "$r"; done
for s in $SIZES; do
  for c in $CONDS; do IFS=: read -r m r <<< "$c"; python h1_bench.py eval "Qwen/Qwen2.5-$s-Instruct" "$m" "$r"; done
  python h1_bench.py collect > /dev/null
done
python h1_bench.py collect
