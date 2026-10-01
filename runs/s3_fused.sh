#!/usr/bin/env bash
# S3: gated token fusion from the S1 rgb model, 2 epochs, checkpoints every 200 steps, val every 400.
# LLM LoRA continues at lr 1e-5; fusion module at lr 1e-4 with AdamW eps 1e-16 (see notebook, S3 pilot v1).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_fused
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --init-adapter runs/s1_rgb/step-3324 --out runs/s3_fused \
    --lr 1e-5 --fusion-lr 1e-4 --fusion-eps 1e-16 \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --eval-every 400 --eval-every-late 400 \
    > runs/s3_fused/train.log 2>&1
