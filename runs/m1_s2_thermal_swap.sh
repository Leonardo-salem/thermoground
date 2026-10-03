#!/usr/bin/env bash
# M1 control, no training: the final S2 model on val with the thermal image replaced by a copy of the RGB image.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m1_s2_thermal_swap
.venv/bin/python -m thermoground.eval --adapter runs/s2_rgbt/step-3324 --modality rgbrgb --out runs/m1_s2_thermal_swap \
    > runs/m1_s2_thermal_swap/eval.log 2>&1
