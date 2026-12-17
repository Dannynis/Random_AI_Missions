#!/bin/bash
# E12: does anchored fine-tuning on clip tags help weak-label T-F localisation when the backbone's token grid has not
# been shaped by label training? Backbone: the self-supervised AudioMAE ViT-B/16 (masked autoencoding on AudioSet, no
# labels). Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E12_CONFIGS = space-separated <mode>@<scene seed offset>, modes frozen | ft | sp0 | sp3e1 | sp1 | sp3e2 | sp2.
#      Weights from $E2_MAE_FILE or $HF_HOME/lab_data/audiomae_pt. E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET pass through.
set -euo pipefail
cd "$(dirname "$0")"
export E2_BACKBONE=audiomae E2_MAE_VARIANT=pt
E3_CONFIGS="${E12_CONFIGS:?set E12_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
