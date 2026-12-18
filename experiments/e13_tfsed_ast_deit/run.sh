#!/bin/bash
# E13: does anchored fine-tuning on clip tags help weak-label T-F localisation on AST when its token grid has never
# seen audio? Backbone: the AST architecture initialised from ImageNet DeiT-B/16-384 (distilled) as in the AST paper,
# with no AudioSet training. Runs E2-bench configurations through the E3 driver (each config resumable in $RUN_DIR).
# usage: run.sh [tiny]
# env: E13_CONFIGS = space-separated <mode>@<scene seed offset>, modes frozen | ft | sp0 | sp3e1 | sp1 | sp3e2 | sp2.
#      DeiT weights from $E2_DEIT_FILE or $HF_HOME/lab_data/deit_b384/model.safetensors; the AST config (architecture
#      only) from the Hugging Face cache. E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET pass through.
set -euo pipefail
cd "$(dirname "$0")"
export E2_BACKBONE=ast E2_AST_INIT=deit
E3_CONFIGS="${E13_CONFIGS:?set E13_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
