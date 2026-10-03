#!/usr/bin/env bash
# M1: the s2 recipe on Qwen3-VL-4B-Instruct (full attention, no Gated DeltaNet), to check that the findings are not
# specific to Qwen3.5. Judged against the Qwen3.5 runs at the same steps. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m1_qwen3vl_s2
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --model Qwen/Qwen3-VL-4B-Instruct --modality rgbt --out runs/m1_qwen3vl_s2 \
    --batch-size 1 --grad-accum 16 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --max-steps 400 --resume \
    >> runs/m1_qwen3vl_s2/train.log 2>&1
