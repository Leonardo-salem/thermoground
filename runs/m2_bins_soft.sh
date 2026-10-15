#!/usr/bin/env bash
# M2: coordinate tokens as in runs/m2_bins.sh, trained against a Gaussian target over neighbouring values (sigma 2
# steps of 1,000) instead of one-hot. Pilot to step 400, judged against the efficient model (77.85) and one-hot
# coordinate tokens (70.28) at 400. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/m2_bins_soft
mkdir -p $out
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --tir-max-pixels 250000 --answer bins --bin-sigma 2 --out $out \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --max-steps 400 --resume \
    >> $out/train.log 2>&1
