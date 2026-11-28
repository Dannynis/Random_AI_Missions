#!/bin/bash
# B1: layer-local training vs backprop with a depth sweep on CIFAR-10/100.
# Three rules (bp, local_ce, ff) x depths x seeds; several cells share one GPU.
# Resumable: each (rule, dataset, depth, seed) cell checkpoints to $RUN_DIR/ckpt
# at epoch level and writes its metrics JSON there when done; summary -> out/.
# usage: run.sh [tiny]
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
[ "${1:-}" = "tiny" ] && export B1_TINY=1
# optional resume across runs: B1_PREV = colon-separated earlier ckpt folders whose finished
# cells (*.json) and partial checkpoints (*.pt) are copied in first
if [ -n "${B1_PREV:-}" ]; then
  for d in ${B1_PREV//:/ }; do cp -n "$d"/*.json "$d"/*.pt "$RUN_DIR/ckpt/" 2>/dev/null || true; done
fi
python b1_depth.py prefetch          # single download before workers share the cache
N=${B1_WORKERS:-3}
rc=0
# B1_WMULTS="2 4" runs several width multipliers in sequence inside one run (B1c)
for WM in ${B1_WMULTS:-${B1_WMULT:-1}}; do
  export B1_WMULT=$WM
  pids=()
  for w in $(seq 0 $((N - 1))); do python b1_depth.py worker "$w" "$N" & pids+=($!); done
  trap 'kill -USR1 ${pids[*]} 2>/dev/null' USR1
  trap 'kill ${pids[*]} 2>/dev/null' TERM
  for p in "${pids[@]}"; do wait "$p" || rc=1; done
  [ $rc -ne 0 ] && break
done
python b1_depth.py collect
exit $rc
