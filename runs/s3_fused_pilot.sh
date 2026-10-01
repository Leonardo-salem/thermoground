#!/usr/bin/env bash
# S3 pilot: the full-run config stopped at step 400 (lr schedule spans both epochs), val at 200 and 400.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_fused_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality fused --init-adapter runs/s1_rgb/step-3324 --out runs/s3_fused_pilot \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --max-steps 400 --eval-every 200 \
    > runs/s3_fused_pilot/train.log 2>&1
