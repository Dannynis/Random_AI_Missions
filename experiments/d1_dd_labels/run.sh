#!/bin/bash
# D1: KRR-learned labels vs early-stopped-teacher soft labels on random real CIFAR images,
# scored on ConvNet / ResNet-18 / ViT / MLP students. Resumable at every stage (files in $RUN_DIR/ckpt).
# usage: run.sh [tiny]      env: D1_DATASETS="cifar10 cifar100" (default both), D1_WORKERS (default 3)
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
[ "${1:-}" = "tiny" ] && export D1_TINY=1
NW=${D1_WORKERS:-3}
DSETS=${D1_DATASETS:-"cifar10 cifar100"}
[ -n "${D1_TINY:-}" ] && DSETS=cifar10
export D1_DATASETS="$DSETS"
python d1_bench.py prefetch
for d in $DSETS; do
  python d1_bench.py teachers "$d" & tp=$!
  python d1_bench.py krr "$d"
  wait "$tp"
done
for stage in select final; do
  [ "$stage" = final ] && python d1_bench.py choose
  pids=()
  for w in $(seq 0 $((NW - 1))); do python d1_bench.py worker $stage $w $NW & pids+=($!); done
  for p in "${pids[@]}"; do wait "$p"; done
done
python d1_bench.py collect
