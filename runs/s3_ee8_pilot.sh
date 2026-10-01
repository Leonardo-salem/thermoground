#!/usr/bin/env bash
# S3 early-exit pilot: thermal image first, RGB second (the box refers to the RGB image); the thermal tokens are
# dropped after LLM layer 8, the other tokens keep their positions. Fresh LLM LoRA from the base model, as S2.
# Batch 1 x accum 16 as S2. Stopped at 800, val at 400 and 800. Re-running the script resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_ee8_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality trgb --early-exit 8 --out runs/s3_ee8_pilot \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --max-steps 800 --eval-every 400 --resume \
    >> runs/s3_ee8_pilot/train.log 2>&1
