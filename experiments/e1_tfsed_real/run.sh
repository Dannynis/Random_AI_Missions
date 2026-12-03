#!/bin/bash
# E1: weak-label T-F segmentation heads (TF-SED lineage) on scenes built from real ESC-50 recordings.
# 9 arms x 5 seeds + a class-blind energy control. Resumable: scenes, per-epoch model checkpoints and
# per-(arm, seed) result JSONs live in $RUN_DIR/ckpt; finished runs keep only their JSON.
# usage: run.sh [tiny]      env: E1_WORKERS (default 2 processes sharing the GPU)
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
[ "${1:-}" = "tiny" ] && export E1_TINY=1
NW=${E1_WORKERS:-2}
python e1_bench.py build
pids=()
for w in $(seq 0 $((NW - 1))); do python e1_bench.py worker $w $NW & pids+=($!); done
trap 'kill ${pids[*]} 2>/dev/null' USR1 TERM
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
python e1_bench.py collect
exit $rc
