#!/bin/bash
# C1b: does a shared corpus still buy bits once the shared codebook is an LLM?
# Resumable: every arm of every model is saved as it finishes and skipped when present.
# usage: run.sh [tiny]    (env: C1B_LMS, C1B_TOK_BUDGET)
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then
  export C1_TINY=1
  LMS=${C1B_LMS:-"Qwen/Qwen2.5-0.5B"}
else
  LMS=${C1B_LMS:-"Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-7B Qwen/Qwen2.5-14B"}
fi
python c1b_bench.py data
for m in $LMS; do python c1b_bench.py bits "$m"; done
python c1b_bench.py collect
touch "$RUN_DIR/out/DONE"
