#!/usr/bin/env bash
# M2: RL fine-tuning of S2 with an IoU reward (GRPO-style: 8 sampled answers per prompt, advantage relative to the
# group, one on-policy update per batch, no KL term). Starts from the final S2 adapter. Pilot: 300 steps of 2
# prompts, val at 150 and 300, judged against S2's val at its last step (84.65, Acc@0.7 74.90, with the same
# unmerged eval). Re-running resumes.
set -euo pipefail
cd "$(dirname "$0")/.."
out=runs/m2_rl_iou
mkdir -p $out
export PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True
.venv/bin/python -m thermoground.rl --init-adapter runs/s2_rgbt/step-3324 --out $out --steps 300 --resume \
    >> $out/train.log 2>&1
