#!/usr/bin/env bash
# S2 pilot: the full-run config stopped at step 400 (lr schedule spans both epochs).
# Batch 1 x accum 16 without gradient checkpointing: two images per sample, 0.59 s/sample and 25.5 GB on MFAD.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s2_rgbt_pilot
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --out runs/s2_rgbt_pilot \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --max-steps 400 \
    > runs/s2_rgbt_pilot/train.log 2>&1
