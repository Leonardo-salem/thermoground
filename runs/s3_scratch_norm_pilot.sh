#!/usr/bin/env bash
# S3 pilot v7 from the base model (as runs/s3_scratch_pilot.sh) plus a LayerNorm on the fusion mlp input.
# TIR LoRA and mlp 1e-4, g 1e-3, AdamW eps 1e-16, mlp output layer zero-initialised. Stopped at 400, val at 200 and 400.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_scratch_norm_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --out runs/s3_scratch_norm_pilot \
    --fusion-lr 1e-4 --gate-lr 1e-3 --fusion-eps 1e-16 --fusion-zero out --fusion-norm \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --max-steps 400 --eval-every 200 \
    > runs/s3_scratch_norm_pilot/train.log 2>&1
