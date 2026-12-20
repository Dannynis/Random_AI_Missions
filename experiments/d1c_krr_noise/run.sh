#!/bin/bash
# D1c: per-step kernel noise against ridge in KRR label learning (see README). Resumable at every stage (files in $RUN_DIR/ckpt).
# usage: run.sh [tiny]      env: D1_DATASETS="cifar10 cifar100" (default both), D1_WORKERS (default 2)
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
[ "${1:-}" = "tiny" ] && export D1_TINY=1
NW=${D1_WORKERS:-2}
export D1_DATASETS=${D1_DATASETS:-"cifar10 cifar100"}
[ -n "${D1_TINY:-}" ] && export D1_DATASETS=cifar10
for d in $D1_DATASETS; do python d1c_bench.py krr "$d"; done
for stage in select final; do
  [ "$stage" = final ] && python d1c_bench.py choose
  pids=()
  for w in $(seq 0 $((NW - 1))); do python d1c_bench.py worker $stage $w $NW & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done
done
python d1c_bench.py collect
