#!/usr/bin/env bash
# S3 pilot v5: as v4 (LLM 1e-5; TIR LoRA, mlp 1e-4; g 1e-3; eps 1e-16) but the mlp output layer starts at zero and g at one.
# Stopped at step 400 (lr schedule spans both epochs), val at 200 and 400.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_fused_pilot5
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --init-adapter runs/s1_rgb/step-3324 --out runs/s3_fused_pilot5 \
    --lr 1e-5 --fusion-lr 1e-4 --gate-lr 1e-3 --fusion-eps 1e-16 --fusion-zero out \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --max-steps 400 --eval-every 200 \
    > runs/s3_fused_pilot5/train.log 2>&1
