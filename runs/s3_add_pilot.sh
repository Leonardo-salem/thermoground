#!/usr/bin/env bash
# S3 pilot v8 from the base model: direct thermal residual z = v_rgb + g * v_tir (g zero at init, no mlp).
# Fresh LLM LoRA lr 1e-4; TIR LoRA 1e-4, g 1e-3, AdamW eps 1e-16. Stopped at 400, val at 200 and 400.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_add_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --out runs/s3_add_pilot \
    --fusion-mode add --fusion-lr 1e-4 --gate-lr 1e-3 --fusion-eps 1e-16 \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --max-steps 400 --eval-every 200 \
    > runs/s3_add_pilot/train.log 2>&1
