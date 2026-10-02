#!/usr/bin/env bash
# S4: the final checkpoints (step 3324) on the test split, once. The final model is S2 with the thermal tokens
# dropped after LLM layer 24; the others are the comparison rows. A model with a metrics.json is not evaluated again.
set -euo pipefail
cd "$(dirname "$0")/.."
ev() {
    name=$1
    shift
    [ -f runs/s4_test/$name/metrics.json ] && return
    mkdir -p runs/s4_test/$name
    .venv/bin/python -m thermoground.eval --split test --out runs/s4_test/$name "$@" > runs/s4_test/$name/eval.log 2>&1
}
ev s2_k24 --adapter runs/s2_rgbt/step-3324 --modality rgbt --early-exit 24
ev s2 --adapter runs/s2_rgbt/step-3324 --modality rgbt
ev s1_rgb --adapter runs/s1_rgb/step-3324 --modality rgb
ev s1_tir --adapter runs/s1_tir/step-3324 --modality tir
ev s3_residual --adapter runs/s3_fused/step-3324 --fusion runs/s3_fused/step-3324/fusion.safetensors --modality fused
