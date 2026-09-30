#!/usr/bin/env bash
# S1 tir: LoRA on the thermal image only, 2 epochs, val every 200 steps in epoch 1 and 400 in epoch 2.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s1_tir
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality tir --out runs/s1_tir \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt \
    > runs/s1_tir/train.log 2>&1
