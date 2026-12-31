#!/bin/bash
# H2: compression of multi-paragraph QA inputs, scored by answer-distribution divergence. Inference only, resumable.
# usage: run.sh [tiny] [model-size ...]     e.g.  run.sh 1.5B 7B 14B     or  run.sh tiny 1.5B
set -euo pipefail
cd "$(dirname "$0")"
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True TOKENIZERS_PARALLELISM=false USE_TF=0 USE_FLAX=0
if [ "${1:-}" = "tiny" ]; then export H2_TINY=1; shift; fi
SIZES=${*:-1.5B 7B 14B}
python h2_bench.py data
python h2_bench.py compressall
for s in $SIZES; do
  python h2_bench.py evalall "Qwen/Qwen2.5-$s-Instruct"
  python h2_bench.py collect
done
