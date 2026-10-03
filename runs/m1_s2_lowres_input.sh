#!/usr/bin/env bash
# M1 control: S2 (RGB + TIR as two images) with both images capped at 65,536 pixels (about 224 x 256, 50-56 visual
# tokens per image, about 110 per sample instead of 1,516), the scale of the benchmark's trained baselines (224 x 224).
# Batch 4 x 4 (same effective batch 16; the small inputs fit). Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m1_s2_lowres_input
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --max-pixels 65536 --out runs/m1_s2_lowres_input \
    --batch-size 4 --grad-accum 4 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
    >> runs/m1_s2_lowres_input/train.log 2>&1
