#!/usr/bin/env bash
# Zero-shot sweep on val: RGB-only and RGB+TIR as two images, for each candidate model.
set -euo pipefail
cd "$(dirname "$0")/.."

for model in Qwen/Qwen3.5-4B Qwen/Qwen3.5-2B Qwen/Qwen3.5-9B Qwen/Qwen3-VL-4B-Instruct Qwen/Qwen3-VL-8B-Instruct; do
    for modality in rgb rgbt; do
        .venv/bin/python -m thermoground.eval --model "$model" --modality "$modality" \
            --out "runs/zeroshot/${model#Qwen/}_$modality"
    done
done
