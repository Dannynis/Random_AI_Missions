#!/bin/bash
# E8: anchored full fine-tuning (L2-SP, feature distillation) on the weak-label T-F bench.
# Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E8_CONFIGS = space-separated <mode>@<scene seed offset>, modes sp3 | sp2 | sp1 | sp0 | fd1 | fd10 (see
#      ../e2_tfsed_pretrained/e2_bench.py), e.g. "sp1@0 sp1@100". E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET pass through.
set -euo pipefail
cd "$(dirname "$0")"
E3_CONFIGS="${E8_CONFIGS:?set E8_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
