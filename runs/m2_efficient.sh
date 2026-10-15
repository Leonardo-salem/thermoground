#!/usr/bin/env bash
# M2: the combined efficient model: S2 with the TIR image capped at 250,000 pixels and plain-number answers, full
# 2 epochs. Val every 400 steps in epoch 1 (judged against S2 at 400 / 800), every 800 in epoch 2 to save GPU time.
# Then one test read with the last adapter. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/m2_efficient
mkdir -p $out
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --modality rgbt --tir-max-pixels 250000 --answer plain --out $out \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 800 --resume \
    >> $out/train.log 2>&1
last=$(ls -d $out/step-* | sort -t- -k2 -n | tail -1)
[ -f $out/test/metrics.json ] || .venv/bin/python -m thermoground.eval --adapter $last --modality rgbt \
    --tir-max-pixels 250000 --answer plain --split test --out $out/test > $out/test.log 2>&1
