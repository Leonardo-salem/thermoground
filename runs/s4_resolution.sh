#!/usr/bin/env bash
# S4 speed/accuracy map, val only: final S1 rgb and S2 with a lower pixel cap for every image, and S2 with only the
# thermal image capped. No retraining; both models were trained at a 1,000,000-pixel cap.
set -euo pipefail
cd "$(dirname "$0")/.."
ev() {
    name=$1
    shift
    [ -f runs/s4_resolution/$name/metrics.json ] && return
    mkdir -p runs/s4_resolution/$name
    .venv/bin/python -m thermoground.eval --out runs/s4_resolution/$name "$@" > runs/s4_resolution/$name/eval.log 2>&1
}
for px in 500000 250000 125000; do
    ev s2_px$px --adapter runs/s2_rgbt/step-3324 --modality rgbt --max-pixels $px
done
for px in 250000 65536; do
    ev s2_tirpx$px --adapter runs/s2_rgbt/step-3324 --modality rgbt --tir-max-pixels $px
done
for px in 500000 250000 125000; do
    ev s1_rgb_px$px --adapter runs/s1_rgb/step-3324 --modality rgb --max-pixels $px
done
