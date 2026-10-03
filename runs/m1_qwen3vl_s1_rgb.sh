#!/usr/bin/env bash
# M1: the s1_rgb recipe on Qwen3-VL-4B-Instruct (full attention, no Gated DeltaNet), to check that the findings are not
# specific to Qwen3.5. Judged against the Qwen3.5 runs at the same steps. Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m1_qwen3vl_s1_rgb
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.train --model Qwen/Qwen3-VL-4B-Instruct --modality rgb --out runs/m1_qwen3vl_s1_rgb \
    --batch-size 2 --grad-accum 8 --no-grad-ckpt --eval-every 400 --eval-every-late 400 --resume \
    >> runs/m1_qwen3vl_s1_rgb/train.log 2>&1
