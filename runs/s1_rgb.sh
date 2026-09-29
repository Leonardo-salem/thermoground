#!/usr/bin/env bash
# S1 rgb: LoRA on RGB only, 2 epochs, val every 200 steps in epoch 1 and 400 in epoch 2.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s1_rgb
.venv/bin/python -m thermoground.train --modality rgb --out runs/s1_rgb \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt \
    > runs/s1_rgb/train.log 2>&1
