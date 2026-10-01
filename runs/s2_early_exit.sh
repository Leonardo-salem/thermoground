#!/usr/bin/env bash
# No training: the final S2 model with the thermal image's tokens dropped after LLM layer k (k=32 is S2 itself).
# Shows how deep into the LLM the thermal tokens are still needed.
set -euo pipefail
cd "$(dirname "$0")/.."
for k in 4 8 16 24; do
    mkdir -p runs/s2_early_exit/k$k
    .venv/bin/python -m thermoground.eval --adapter runs/s2_rgbt/step-3324 --modality rgbt --early-exit $k \
        --out runs/s2_early_exit/k$k > runs/s2_early_exit/k$k/eval.log 2>&1
done
