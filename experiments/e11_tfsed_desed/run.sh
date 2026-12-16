#!/bin/bash
# E11: does the mild L2-SP anchor (E9) improve weak-label event localisation on real recordings (DESED)?
# Runs one or more backbone modes in sequence, each in its own resumable sub-folder of $RUN_DIR; features are built
# once into a cache shared by all modes. Per-epoch model checkpoints and per-seed result JSONs live in
# $RUN_DIR/<mode>/ckpt; finished seeds keep only their JSON.
# usage: run.sh [tiny]
# env: E11_MODES = space-separated modes (default "frozen ft sp1 sp3e1 sp0 sp3e2 sp2"),
#      E2_BACKBONE (ast | audiomae), E2_AST, E11_DESED_DIR, E11_FEAT_DIR, E11_BATCH, E11_WORKERS (default 1).
#      The backbone weights and the DESED audio must already be on disk (HF_HUB_OFFLINE=1 by default).
set -euo pipefail
cd "$(dirname "$0")"
BASE=${RUN_DIR:?RUN_DIR must be set}
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
export HF_HUB_OFFLINE=${HF_HUB_OFFLINE:-1} USE_TF=0
[ "${1:-}" = "tiny" ] && export E2_TINY=1
python -c "import psds_eval" 2>/dev/null || pip install -q psds_eval
NW=${E11_WORKERS:-1}
python e11_bench.py build
rc=0
mkdir -p "$BASE/out"
for mode in ${E11_MODES:-frozen ft sp1 sp3e1 sp0 sp3e2 sp2}; do
  echo "=== E11 mode $mode"
  export E2_MODE=$mode RUN_DIR=$BASE/$mode
  pids=()
  for w in $(seq 0 $((NW - 1))); do python e11_bench.py worker $w $NW & pids+=($!); done
  trap 'kill ${pids[*]} 2>/dev/null' USR1 TERM
  for p in "${pids[@]}"; do wait $p || rc=1; done
  python e11_bench.py collect || rc=1
  [ -f "$RUN_DIR/out/summary.json" ] && cp "$RUN_DIR/out/summary.json" "$BASE/out/summary_${mode}.json"
done
exit $rc
