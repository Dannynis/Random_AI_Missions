#!/bin/bash
# E9: does a mild L2-SP anchor improve weak-label T-F localisation? (confirmation, dose, second AST checkpoint)
# Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E9_CONFIGS = space-separated <mode>@<scene seed offset>, modes frozen | ft | sp0 | sp3e1 | sp1 | sp3e2 | sp2
#      (see ../e2_tfsed_pretrained/e2_bench.py), e.g. "frozen@300 sp1@300". E2_AST selects the checkpoint (default
#      AST 10-10; the replication uses MIT/ast-finetuned-audioset-16-16-0.442). E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET
#      pass through.
set -euo pipefail
cd "$(dirname "$0")"
E3_CONFIGS="${E9_CONFIGS:?set E9_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
