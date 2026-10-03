#!/usr/bin/env bash
# M2: S2 with FP8 weights (block-scaled e4m3, Qwen-style bf16 module list) served by TensorRT-LLM: val accuracy and
# batch-1 latency, against bf16 in runs/s4_trtllm.sh.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/m2_fp8_trtllm
[ -d data/models/s2/fp8 ] || .venv/bin/python -m thermoground.export --adapter runs/s2_rgbt/step-3324 --out data/models/s2 --fp8 \
    > runs/m2_fp8_trtllm/export.log 2>&1
PATH=$PWD/data/venv-trtllm/bin:$PATH data/venv-trtllm/bin/python -m thermoground.trtllm --model data/models/s2/fp8 \
    --modality rgbt --out runs/m2_fp8_trtllm/s2 > runs/m2_fp8_trtllm/s2.log 2>&1
