#!/usr/bin/env bash
# M2: batch-1 latency of the plain-answer pilot (step 800), HF generate and TensorRT-LLM, same setup as
# runs/s4_latency.sh and runs/s4_trtllm.sh for S2 with JSON answers.
set -euo pipefail
cd "$(dirname "$0")/.."
a=runs/m2_plain_answer/step-800
mkdir -p runs/m2_plain_answer/latency
.venv/bin/python -m thermoground.latency --adapter $a --modality rgbt --answer plain --out runs/m2_plain_answer/latency \
    > runs/m2_plain_answer/latency/latency.log 2>&1
[ -d data/models/s2_plain/bf16 ] || .venv/bin/python -m thermoground.export --adapter $a --out data/models/s2_plain \
    > runs/m2_plain_answer/export.log 2>&1
PATH=$PWD/data/venv-trtllm/bin:$PATH data/venv-trtllm/bin/python -m thermoground.trtllm --model data/models/s2_plain/bf16 \
    --modality rgbt --answer plain --out runs/m2_plain_answer/trtllm > runs/m2_plain_answer/trtllm.log 2>&1
