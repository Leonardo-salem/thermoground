#!/usr/bin/env bash
# M2: illumination-aware thermal token budgets. S2 recipe, but each training sample gets a random thermal budget:
# no thermal image (RGB-only prompt), 65k, 250k pixels, or the full S2 input. In-training val at full thermal.
# Pilot to step 800 (--max-steps; the lr schedule still spans 2 epochs); remove --max-steps and re-run to continue.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m2_token_budget
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt_budget --out runs/m2_token_budget \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --max-steps 800 --resume \
    >> runs/m2_token_budget/train.log 2>&1
