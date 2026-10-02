#!/usr/bin/env bash
# S4: S2 merged and served by TensorRT-LLM (PyTorch backend, CUDA graphs) from its own environment
# (data/venv-trtllm, requirements-trtllm.txt): val accuracy with the engine's batching, then batch-1 latency.
set -euo pipefail
cd "$(dirname "$0")/.."
mkdir -p runs/s4_trtllm
# merged bf16 weights (8.5 GB) on the data volume
[ -d data/models/s2/bf16 ] || .venv/bin/python -m thermoground.export --adapter runs/s2_rgbt/step-3324 --out data/models/s2 \
    > runs/s4_trtllm/export.log 2>&1
PATH=$PWD/data/venv-trtllm/bin:$PATH data/venv-trtllm/bin/python -m thermoground.trtllm --model data/models/s2/bf16 --modality rgbt --out runs/s4_trtllm/s2 \
    > runs/s4_trtllm/s2.log 2>&1
