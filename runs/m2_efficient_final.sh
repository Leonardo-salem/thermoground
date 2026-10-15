#!/usr/bin/env bash
# M2: the finished efficient model (last adapter of runs/m2_efficient) in FP8 under TensorRT-LLM with the image
# processor on the GPU: val accuracy and batch-1 latency, the fast model's speed row.
set -euo pipefail
cd "$(dirname "$0")/.."
a=$(ls -d runs/m2_efficient/step-* | sort -t- -k2 -n | tail -1)
[ -d data/models/efficient/fp8 ] || .venv/bin/python -m thermoground.export --adapter $a --out data/models/efficient --fp8 \
    > runs/m2_efficient/export_final.log 2>&1
PATH=$PWD/data/venv-trtllm/bin:$PATH data/venv-trtllm/bin/python -m thermoground.trtllm --model data/models/efficient/fp8 \
    --modality rgbt --tir-max-pixels 250000 --answer plain --mm-device cuda --out runs/m2_efficient/trtllm_final \
    > runs/m2_efficient/trtllm_final.log 2>&1
