#!/usr/bin/env bash
# S3: gated thermal residual z = v_rgb + g * v_tir on the merged visual tokens (g zero at init; TIR through its own
# vision-tower copy with LoRA r48), trained from the base model like S1/S2: 2 epochs, checkpoints every 200 steps,
# val every 400. LLM LoRA lr 1e-4; TIR LoRA 1e-4; g 1e-3; AdamW eps 1e-16 for the fusion (see notebook, S3 pilots v1-v8).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_fused
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --out runs/s3_fused \
    --fusion-mode add --fusion-lr 1e-4 --gate-lr 1e-3 --fusion-eps 1e-16 \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --eval-every 400 --eval-every-late 400 \
    > runs/s3_fused/train.log 2>&1
