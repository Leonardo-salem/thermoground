#!/usr/bin/env bash
# M2: S2 trained to answer with four plain numbers ("x1 y1 x2 y2", 0 to 1000; 17 tokens instead of 28 for the JSON).
# Pilot to step 800 (--max-steps; the lr schedule still spans 2 epochs); val every 400. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m2_plain_answer
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --answer plain --out runs/m2_plain_answer \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --max-steps 800 --resume \
    >> runs/m2_plain_answer/train.log 2>&1
