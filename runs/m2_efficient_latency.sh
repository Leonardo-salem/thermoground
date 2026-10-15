#!/usr/bin/env bash
# M2: the efficient model at step 800 (250k thermal, plain answers) exported to FP8 and run in TensorRT-LLM: val
# accuracy and batch-1 latency, same setup as runs/m2_fp8_trtllm.sh for S2.
set -euo pipefail
cd "$(dirname "$0")/.."
a=runs/m2_efficient/step-800
[ -d data/models/efficient/fp8 ] || .venv/bin/python -m thermoground.export --adapter $a --out data/models/efficient --fp8 \
    > runs/m2_efficient/export.log 2>&1
PATH=$PWD/data/venv-trtllm/bin:$PATH data/venv-trtllm/bin/python -m thermoground.trtllm --model data/models/efficient/fp8 \
    --modality rgbt --tir-max-pixels 250000 --answer plain --out runs/m2_efficient/trtllm_fp8 \
    > runs/m2_efficient/trtllm_fp8.log 2>&1
