#!/bin/bash
# E5: which AST sublayer, when fine-tuned on clip tags, destroys weak-label T-F localisation: attention or MLP?
# Runs E2-bench configurations through the E3 driver (each config in its own resumable sub-folder of $RUN_DIR).
# usage: run.sh [tiny]
# env: E5_CONFIGS = space-separated <mode>@<scene seed offset>, modes attn | mlp (see ../e2_tfsed_pretrained/e2_bench.py),
#      e.g. "attn@0 attn@100". E2_ARMS, E2_WORKERS, E1_ESC50_PARQUET are passed through.
set -euo pipefail
cd "$(dirname "$0")"
E3_CONFIGS="${E5_CONFIGS:?set E5_CONFIGS}" exec bash ../e3_tfsed_locality/run.sh "$@"
