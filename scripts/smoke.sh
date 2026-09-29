#!/usr/bin/env bash
# Smoke test before a full run: 64 train samples, 30 steps, eval on 64 val samples.
# Usage: scripts/smoke.sh <modality> [extra train.py args]
set -euo pipefail
cd "$(dirname "$0")/.."
modality=${1:-rgb}
shift || true
.venv/bin/python -m thermoground.train --modality "$modality" --out "runs/smoke_$modality" \
    --limit 64 --epochs 12 --max-steps 30 --eval-every 30 --eval-limit 64 "$@"
