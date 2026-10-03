#!/usr/bin/env bash
# M1: S2 repeated with seed 1 (LoRA init and data order); everything else as runs/s2_rgbt.sh, plus val every 400
# steps and --resume. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m1_s2_seed1
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --seed 1 --out runs/m1_s2_seed1 \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
    >> runs/m1_s2_seed1/train.log 2>&1
