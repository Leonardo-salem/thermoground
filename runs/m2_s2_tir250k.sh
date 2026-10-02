#!/usr/bin/env bash
# M2: S2 (RGB image 1, TIR image 2) with the TIR image capped at 250,000 pixels in training and eval; everything else
# as runs/s2_rgbt.sh. About a third fewer visual tokens. Judged against S2 at steps 400 and 800 (78.15 / 80.07) and
# stopped there if it falls clearly behind. Re-running the script resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m2_s2_tir250k
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --tir-max-pixels 250000 --out runs/m2_s2_tir250k \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
    >> runs/m2_s2_tir250k/train.log 2>&1
