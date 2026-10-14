#!/usr/bin/env bash
# M1: S2 trained once per sub-dataset, the benchmark's protocol (same recipe: 2 epochs over that train split,
# batch 1 x 16, val on that sub-dataset every 400 steps). Then each final model reads its own test split once.
# Re-running resumes training and skips finished test evals.
set -euo pipefail
cd "$(dirname "$0")/.."
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
for ds in m3fd flir mfad; do
    out=runs/m1_s2_$ds
    mkdir -p $out
    .venv/bin/python -m thermoground.train --modality rgbt --datasets $ds --out $out \
        --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
        >> $out/train.log 2>&1
    last=$(ls -d $out/step-* | sort -t- -k2 -n | tail -1)
    [ -f $out/test/metrics.json ] || .venv/bin/python -m thermoground.eval --adapter $last --modality rgbt \
        --datasets $ds --split test --out $out/test > $out/test.log 2>&1
done
