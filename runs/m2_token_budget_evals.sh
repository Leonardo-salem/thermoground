#!/usr/bin/env bash
# M2: the token-budget pilot (step 800) on val at each fixed thermal budget: none (RGB-only prompt), 65k, 250k, full.
# Brightness rules are then scored offline by taking each sample's answer from the run its budget selects.
set -euo pipefail
cd "$(dirname "$0")/.."
a=runs/m2_token_budget/step-800
ev() {
    name=$1
    shift
    [ -f runs/m2_token_budget/eval_$name/metrics.json ] && return
    .venv/bin/python -m thermoground.eval --adapter $a --out runs/m2_token_budget/eval_$name "$@" \
        > runs/m2_token_budget/eval_$name.log 2>&1
}
ev none --modality rgb
ev tir65k --modality rgbt --tir-max-pixels 65536
ev tir250k --modality rgbt --tir-max-pixels 250000
ev full --modality rgbt
