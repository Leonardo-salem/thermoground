#!/usr/bin/env bash
# M1 control: S2's recipe and prompt with image 2 replaced by a copy of the RGB image (same visual tokens and
# compute as S2, no thermal information). Compared with S1 rgb and S2 at the same steps. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m1_rgbrgb
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbrgb --out runs/m1_rgbrgb \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
    >> runs/m1_rgbrgb/train.log 2>&1
