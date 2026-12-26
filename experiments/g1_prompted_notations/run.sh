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
  M=Qwen/Qwen2.5-$s-Instruct
  # greedy, every arm; cot first because the budget arm is set from its median length
  for t in gsm8k prontoqa strategyqa; do
    for a in cot direct concise cod eqs domain budget; do python g1_bench.py gen "$M" "$t" "$a"; done
  done
  # sampled runs (T=0.7, 3 seeds) on the fixed 300-item subset, for the arms the criteria compare
  if [ -z "${G1_TINY:-}" ]; then
    for seed in 0 1 2; do for t in gsm8k prontoqa strategyqa; do
      for a in cot concise eqs domain; do python g1_bench.py gen "$M" "$t" "$a" "$seed"; done
    done; done
  fi
  python g1_bench.py collect > /dev/null
done
python g1_bench.py collect
