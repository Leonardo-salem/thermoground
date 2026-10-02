#!/usr/bin/env bash
# S4: batch-1 latency on 150 val samples (50 per sub-dataset), split into image loading, preprocessing, vision encoder,
# LLM prefill and answer decoding. HF transformers generate, bf16 unless noted.
set -euo pipefail
cd "$(dirname "$0")/.."
lat() {
    name=$1
    shift
    mkdir -p runs/s4_latency/$name
    .venv/bin/python -m thermoground.latency --out runs/s4_latency/$name "$@" > runs/s4_latency/$name/latency.log 2>&1
}
lat s1_rgb --adapter runs/s1_rgb/step-3324 --modality rgb
lat s2 --adapter runs/s2_rgbt/step-3324 --modality rgbt
lat s2_k24 --adapter runs/s2_rgbt/step-3324 --modality rgbt --early-exit 24
lat s2_fp8 --model runs/s4_fp8/fp8 --modality rgbt
