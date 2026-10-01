#!/usr/bin/env bash
# S3 pilot v2: LLM LoRA continues from S1 rgb at lr 1e-5; fusion module at lr 1e-4 with AdamW eps 1e-16.
# Stopped at step 400 (lr schedule spans both epochs), val at 200 and 400.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_fused_pilot2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --init-adapter runs/s1_rgb/step-3324 --out runs/s3_fused_pilot2 \
    --lr 1e-5 --fusion-lr 1e-4 --fusion-eps 1e-16 \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --max-steps 400 --eval-every 200 \
    > runs/s3_fused_pilot2/train.log 2>&1
