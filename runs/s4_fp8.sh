#!/usr/bin/env bash
# S4: S2 merged and exported with FP8 weights in the LLM (vision tower bf16); val, then test once, with the same
# eval as bf16 (runs/s2_rgbt/eval-step3324, runs/s4_test/s2).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s4_fp8
[ -d runs/s4_fp8/fp8 ] || .venv/bin/python -m thermoground.export --adapter runs/s2_rgbt/step-3324 --out runs/s4_fp8 --fp8 \
    > runs/s4_fp8/export.log 2>&1
for split in val test; do
    [ -f runs/s4_fp8/eval_$split/metrics.json ] && continue
    .venv/bin/python -m thermoground.eval --model runs/s4_fp8/fp8 --modality rgbt --split $split \
        --out runs/s4_fp8/eval_$split > runs/s4_fp8/eval_$split.log 2>&1
done
