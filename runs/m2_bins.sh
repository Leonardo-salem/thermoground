#!/usr/bin/env bash
# M2: one token per box coordinate (values 0..1000 as the last 1,001 ordinary vocabulary ids, rows trained and
# started from their digits), thermal capped at 250k; otherwise the S2 recipe. Pilot to step 800 (the lr schedule
# still spans 2 epochs), judged against the efficient model (250k thermal, plain answers) at 400 / 800: 77.85 / 79.68.
# Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/m2_bins
mkdir -p $out
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --tir-max-pixels 250000 --answer bins --out $out \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --max-steps 800 --resume \
    >> $out/train.log 2>&1
