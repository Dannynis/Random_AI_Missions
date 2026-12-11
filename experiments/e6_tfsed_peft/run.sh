#!/bin/bash
# E6: does any small adaptation (LayerNorm-only, bias-only, LoRA, LP-FT) keep frozen AST's weak-label T-F locality?
# Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E6_CONFIGS = space-separated <mode>@<scene seed offset>, modes ln | bias | lora | lpft (see
#      ../e2_tfsed_pretrained/e2_bench.py), e.g. "lpft@0 lpft@100". E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET pass through.
set -euo pipefail
cd "$(dirname "$0")"
E3_CONFIGS="${E6_CONFIGS:?set E6_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
