#!/bin/bash
# E4: does fine-tuning on clip tags also destroy a pretrained CNN's T-F localisation?
# The E3 runner with the CNN14 backbone: runs each <mode>@<scene seed offset> in E4_CONFIGS in its own sub-folder of
# $RUN_DIR (resumable) and copies each summary to $RUN_DIR/out/summary_<mode>_s<offset>.json.
# usage: run.sh [tiny]
# env: E4_CONFIGS (e.g. "ft@0 ft@100"; modes ft | frozen | top2), E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET.
# Needs the CNN14 16 kHz AudioSet checkpoint as a plain state dict at $HF_HOME/lab_data/panns/cnn14_16k_state.pt.
set -euo pipefail
cd "$(dirname "$0")"
export E2_BACKBONE=cnn14 E3_CONFIGS=${E4_CONFIGS:?set E4_CONFIGS}
exec bash ../e3_tfsed_locality/run.sh "$@"
