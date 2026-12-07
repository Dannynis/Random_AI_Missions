#!/bin/bash
# E3: does fine-tuning on clip tags destroy a pretrained audio transformer's T-F localisation?
# Runs one or more E2 configurations in sequence, each in its own sub-folder of $RUN_DIR (each resumable).
# usage: run.sh [tiny]
# env: E3_CONFIGS = space-separated list of <mode>@<scene seed offset>, e.g. "ft@100 frozen@100" or "top2@0 top4@0"
#      (modes: see ../e2_tfsed_pretrained/e2_bench.py; offset 0 = the E1/E2 scenes, 100 = a fresh scene set).
#      E2_ARMS (default gwrp995_gate,strong), E2_WORKERS, E1_ESC50_PARQUET are passed through.
set -euo pipefail
cd "$(dirname "$0")"
BASE=${RUN_DIR:?RUN_DIR must be set}
export E2_ARMS=${E2_ARMS:-gwrp995_gate,strong}
rc=0
for cfg in ${E3_CONFIGS:?set E3_CONFIGS}; do
  mode=${cfg%@*}; off=${cfg#*@}
  echo "=== E3 config $cfg"
  E2_MODE=$mode E1_SCENE_SEED_OFFSET=$off RUN_DIR=$BASE/$mode-s$off bash ../e2_tfsed_pretrained/run.sh "$@" || rc=1
  mkdir -p "$BASE/out"
  [ -f "$BASE/$mode-s$off/out/summary.json" ] && cp "$BASE/$mode-s$off/out/summary.json" "$BASE/out/summary_${mode}_s$off.json"
done
exit $rc
