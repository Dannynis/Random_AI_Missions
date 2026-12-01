#!/bin/bash
# B7 step 1: baseline active-learning rules on hard pools (long-tail + label noise),
# reusing the A2 library and its cached DINOv2 features.
# usage: run.sh tiny | baselines [feat] | tiny_policy | policy [feat] | tiny_switch | switch [feat]
#   switch = step 3: regime detector + fixed rule (b7_switch.py), calibrated on synthetic tasks only.
#   policy = step 2: meta-train the regime-aware policy (b7_policy.py train), then evaluate every arm.
#   features are extracted via the A2 extractor into the shared $LAB_DATA/features cache (reused if present);
#   per-(task, method, seed) results live in $RUN_DIR/ckpt (resumable); summary in $RUN_DIR/out.
set -euo pipefail
cd "$(dirname "$0")"
export LAB_DATA=${LAB_DATA:-$HF_HOME/lab_data}
export PYTHONPATH="$(cd ../a2_al_policy && pwd):${PYTHONPATH:-}"
MODE=${1:-baselines}; FEATM=${2:-dinov2-base}
A2=../a2_al_policy
if [ "$MODE" = tiny ]; then
  export AL_TINY=1
  for d in cifar10 cifar100; do (cd "$A2" && python extract.py dinov2-small "$d" --tiny); done
  python b7_bench.py baselines dinov2-small
  python b7_bench.py collect
  exit 0
fi
if [ "$MODE" = tiny_policy ]; then
  export AL_TINY=1
  for d in cifar10 cifar100; do (cd "$A2" && python extract.py dinov2-small "$d" --tiny); done
  python b7_policy.py train dinov2-small
  python b7_policy.py eval dinov2-small
  exit 0
fi
if [ "$MODE" = tiny_switch ]; then
  export AL_TINY=1
  for d in cifar10 cifar100; do (cd "$A2" && python extract.py dinov2-small "$d" --tiny); done
  python b7_switch.py eval dinov2-small
  exit 0
fi
if [ "$MODE" = switch ]; then
  for d in cifar10 cifar100; do (cd "$A2" && python extract.py "$FEATM" "$d"); done
  python b7_switch.py eval "$FEATM"
  python b7_switch.py collect "$FEATM"
  exit 0
fi
if [ "$MODE" = policy ]; then
  for d in cifar10 cifar100; do (cd "$A2" && python extract.py "$FEATM" "$d"); done
  python b7_policy.py train "$FEATM"
  python b7_policy.py eval "$FEATM"
  python b7_policy.py collect
  exit 0
fi
for d in cifar10 cifar100; do (cd "$A2" && python extract.py "$FEATM" "$d"); done
python b7_bench.py "$MODE" "$FEATM"
python b7_bench.py collect
