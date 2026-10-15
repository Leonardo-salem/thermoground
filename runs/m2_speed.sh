#!/usr/bin/env bash
# M2 speed track (a, b) on the efficient model (step 800, FP8, 250k thermal, plain answers) in TensorRT-LLM: as
# measured before, then with the image processor on the GPU, then also reusing the image prefix for a second
# question on the same frame. Val accuracy must not change.
set -euo pipefail
cd "$(dirname "$0")/.."
m=data/models/efficient/fp8
run() {
    PATH=$PWD/data/venv-trtllm/bin:$PATH data/venv-trtllm/bin/python -m thermoground.trtllm --model $m --modality rgbt \
        --tir-max-pixels 250000 --answer plain --out runs/m2_speed/$1 "${@:2}" > runs/m2_speed/$1.log 2>&1
}
mkdir -p runs/m2_speed
[ -f runs/m2_speed/base/metrics.json ] || run base
[ -f runs/m2_speed/gpu_pre/metrics.json ] || run gpu_pre --mm-device cuda
[ -f runs/m2_speed/gpu_pre_reuse/metrics.json ] || run gpu_pre_reuse --mm-device cuda --snapshot-at 576 1024 1248
