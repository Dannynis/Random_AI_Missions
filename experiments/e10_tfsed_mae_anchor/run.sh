#!/bin/bash
# E10: does the mild L2-SP anchor result (E9) replicate on a non-AST audio transformer (AudioMAE ViT-B/16)?
# Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E10_CONFIGS = space-separated <mode>@<scene seed offset>, modes frozen | ft | sp0 | sp3e1 | sp1 | sp3e2 | sp2.
#      The backbone is AudioMAE (E2_BACKBONE=audiomae; weights from $E2_MAE_FILE or $HF_HOME/lab_data/audiomae).
#      E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET pass through.
set -euo pipefail
cd "$(dirname "$0")"
export E2_BACKBONE=audiomae
E3_CONFIGS="${E10_CONFIGS:?set E10_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
