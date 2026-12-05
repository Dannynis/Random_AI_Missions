#!/bin/bash
# E2: the E1 weak-label T-F segmentation heads on a pretrained audio transformer.
# 5 arms x 5 seeds + class-blind energy controls, for one backbone mode per run.
# Resumable: scenes, features, per-epoch model checkpoints and per-(arm, seed) result JSONs live in
# $RUN_DIR/ckpt; finished runs keep only their JSON.
# usage: run.sh [tiny]
# env: E2_MODE=ft|frozen|scratch (default ft), E2_WORKERS (default 2 processes sharing the GPU),
#      E1_ESC50_PARQUET (optional folder with the ESC-50 parquet files). The backbone checkpoint must
#      already be in the Hugging Face cache (HF_HUB_OFFLINE=1 by default).
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} USE_TF=0
[ "${1:-}" = "tiny" ] && export E2_TINY=1
NW=${E2_WORKERS:-2}
python e2_bench.py build
pids=()
for w in $(seq 0 $((NW - 1))); do python e2_bench.py worker $w $NW & pids+=($!); done
trap 'kill ${pids[*]} 2>/dev/null' USR1 TERM
rc=0; for p in "${pids[@]}"; do wait $p || rc=1; done
python e2_bench.py collect
exit $rc
