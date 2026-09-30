#!/usr/bin/env bash
# S1 rgb pilot: the full-run config stopped at step 400 (lr schedule spans both epochs).
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s1_rgb_pilot
.venv/bin/python -m thermoground.train --modality rgb --out runs/s1_rgb_pilot --max-steps 400 \
    > runs/s1_rgb_pilot/train.log 2>&1
