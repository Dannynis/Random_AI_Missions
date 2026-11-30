#!/bin/bash
# C1: an LLM as the shared codebook for sentences vs the gist retrieve-and-edit codec.
# Lossless code length under a ladder of causal LMs, then a lossy "paraphrase, then code" arm.
# Resumable: every step writes one JSON into $RUN_DIR/ckpt and is skipped when present.
# usage: run.sh [tiny]    (env: C1_LMS, C1_PAIRS="coder:instruct ...", C1_N, C1_K)
set -euo pipefail
cd "$(dirname "$0")"
export TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then
  export C1_TINY=1 C1_K=4
  LMS=${C1_LMS:-"gpt2 Qwen/Qwen2.5-0.5B"}
  PAIRS=${C1_PAIRS:-"Qwen/Qwen2.5-0.5B:Qwen/Qwen2.5-0.5B-Instruct"}
else
  LMS=${C1_LMS:-"gpt2 gpt2-medium Qwen/Qwen2.5-0.5B Qwen/Qwen2.5-1.5B Qwen/Qwen2.5-3B Qwen/Qwen2.5-7B"}
  PAIRS=${C1_PAIRS:-"Qwen/Qwen2.5-7B:Qwen/Qwen2.5-3B-Instruct Qwen/Qwen2.5-1.5B:Qwen/Qwen2.5-3B-Instruct"}
fi
python c1_bench.py data
for m in $LMS; do python c1_bench.py bits "$m"; done
for p in $PAIRS; do python c1_bench.py para "${p#*:}"; python c1_bench.py score "${p%%:*}" "${p#*:}"; done
python c1_bench.py collect
touch "$RUN_DIR/out/DONE"
