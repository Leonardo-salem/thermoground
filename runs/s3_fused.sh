#!/usr/bin/env bash
# S3: gated token fusion from the S1 rgb model, 2 epochs, checkpoints every 200 steps, val every 400.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_fused
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --init-adapter runs/s1_rgb/step-3324 --out runs/s3_fused \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --eval-every 400 --eval-every-late 400 \
    > runs/s3_fused/train.log 2>&1
