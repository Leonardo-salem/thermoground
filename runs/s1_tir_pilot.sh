#!/usr/bin/env bash
# S1 tir pilot: the full-run config stopped at step 400 (lr schedule spans both epochs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s1_tir_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality tir --out runs/s1_tir_pilot \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --max-steps 400 \
    > runs/s1_tir_pilot/train.log 2>&1
