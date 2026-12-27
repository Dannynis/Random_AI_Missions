#!/bin/bash
# G1: prompted reasoning notations, rate-accuracy frontier across model size.
# Resumable: every (model, task, arm, run) shard is a jsonl file appended batch by batch; finished items are skipped.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 3B 7B     or  run.sh 14B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export G1_TINY=1; shift; fi
SIZES=${*:-1.5B 3B 7B 14B}
python g1_bench.py data
for s in $SIZES; do
  # one process per model: greedy on every arm (cot first, since the budget arm is set from its median length),
  # then sampled runs (T=0.7, seeds 0-2) on the fixed 300-item subset for cot, concise, eqs and domain
  python g1_bench.py sweep "Qwen/Qwen2.5-$s-Instruct"
  python g1_bench.py collect > /dev/null
done
python g1_bench.py collect
