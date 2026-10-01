#!/usr/bin/env bash
# S3 early exit at k = 16: thermal image first, RGB second (the box refers to the RGB image); the thermal tokens are
# dropped after LLM layer 16. Same recipe as runs/s3_ee8_pilot.sh, full 2 epochs, val every 400 steps.
# Judged against S1 rgb and S2 at steps 400 and 800 and stopped there if it is not ahead of RGB alone.
# Re-running the script resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s3_ee16
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality trgb --early-exit 16 --out runs/s3_ee16 \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
    >> runs/s3_ee16/train.log 2>&1
