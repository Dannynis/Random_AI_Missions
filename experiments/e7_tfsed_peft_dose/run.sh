#!/bin/bash
# E7: learning-rate dose of two E6 adaptations (BitFit at 3e-3 / 1e-2, LoRA at 5e-5) on the weak-label T-F bench.
# Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E7_CONFIGS = space-separated <mode>@<scene seed offset>, modes bias3e3 | bias1e2 | lora5e5
#      (see ../e2_tfsed_pretrained/e2_bench.py). E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET pass through.
set -euo pipefail
cd "$(dirname "$0")"
E3_CONFIGS="${E7_CONFIGS:-bias3e3@0 bias1e2@0 lora5e5@0 bias3e3@100 bias1e2@100}" exec bash ../e3_tfsed_locality/run.sh "$@"
