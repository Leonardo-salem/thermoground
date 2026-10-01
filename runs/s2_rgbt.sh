#!/usr/bin/env bash
# S2: LoRA on RGB and TIR as two images, 2 epochs, val every 200 steps in epoch 1 and 400 in epoch 2.
# Batch 1 x accum 16 without gradient checkpointing: two images per sample, 0.59 s/sample and 25.5 GB on MFAD.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s2_rgbt
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --out runs/s2_rgbt \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt \
    > runs/s2_rgbt/train.log 2>&1
