# thermoground

RGB-thermal visual grounding with a small open vision-language model. Given an RGB image, a co-registered thermal
(TIR) image and a referring expression, the model returns the box of the described object. Base model: Qwen3.5-4B
with LoRA, trained on the three train splits of RGBT-GroundBench (RefFLIR, RefM3FD, RefMFAD).

## Results

Test split, Acc@0.5 (IoU >= 0.5), as overall / testA / testB / testC. testA: normal-size objects in normal or strong
light; testB: weak or very weak light; testC: objects under 1% of the image.

| Method | RefFLIR | RefM3FD | RefMFAD |
|---|---|---|---|
| Best published number per cell | 76.76 / 93.64 / 71.84 / 58.68 | 75.03 / 94.64 / 80.75 / 57.36 | 67.58 / 91.52 / 64.80 / 51.73 |
| RGBT-VGNet (benchmark paper, trained, 224 px) | 72.43 / 89.64 / 69.22 / 52.53 | 74.89 / 94.16 / 80.75 / 55.52 | 67.58 / 91.29 / 64.80 / 51.18 |
| GLM-4.6V (zero-shot, RGB+TIR, full resolution) | 76.76 / 93.64 / 70.25 / 58.68 | 75.03 / 93.02 / 77.06 / 57.36 | 64.99 / 84.30 / 62.22 / 51.73 |
| **S2: RGB + TIR as two images** | **88.50 / 96.54 / 86.88 / 79.13** | **87.79 / 98.21 / 89.03 / 77.92** | **83.22 / 94.68 / 81.32 / 75.04** |
| S2, one model per sub-dataset (the paper's protocol) | 87.60 / 95.94 / 87.03 / 77.89 | 87.71 / 97.73 / 88.39 / 78.19 | 83.95 / 94.30 / 82.30 / 76.34 |
| Fast model: S2 with thermal at 250k pixels, plain-number answers | 86.60 / 96.42 / 83.44 / 75.41 | 86.39 / 98.21 / 85.92 / 75.38 | 82.96 / 94.30 / 81.24 / 74.65 |
| S2, FP8 weights | 87.64 / 95.94 / 86.25 / 77.79 | 87.39 / 98.13 / 88.39 / 77.27 | 83.22 / 94.55 / 81.53 / 75.12 |
| S2, thermal tokens dropped after layer 24 | 87.64 / 96.18 / 85.16 / 77.69 | 87.39 / 98.21 / 88.12 / 77.27 | 82.92 / 94.55 / 80.83 / 74.61 |
| S1: RGB only | 83.65 / 95.34 / 74.84 / 70.87 | 84.19 / 97.32 / 81.99 / 71.70 | 82.40 / 93.66 / 80.59 / 74.10 |
| S1: TIR only | 83.70 / 94.03 / 81.88 / 72.21 | 79.66 / 94.24 / 86.56 / 64.61 | 72.48 / 89.73 / 70.43 / 60.14 |
| S3: gated thermal residual | 83.94 / 95.70 / 76.09 / 70.76 | 84.27 / 97.40 / 82.18 / 72.08 | 82.40 / 93.92 / 80.26 / 74.17 |

Acc@0.7 overall, S2: 74.24 / 80.06 / 75.97 (per sub-dataset 73.34 / 80.40 / 76.67; RGBT-VGNet 53.85 / 62.18 / 55.16). Every answer parsed. Paired McNemar
tests on test: S2 vs S1 RGB +2.70 overall, +4.11 on testB, +4.09 on testC (all p < 1e-17); FP8 vs bf16 -0.33
(p = 0.03); the layer-24 drop vs S2 -0.45 (p = 0.001); S3 vs S1 RGB +0.09 (p = 0.67); one model per sub-dataset vs
the union model -0.90 / -0.08 / +0.73 (p = 0.09 / 0.89 / 0.04); the fast model vs S2 -1.90 / -1.40 / -0.26
(p = 0.001 / <0.001 / 0.50), mostly at night and on small objects.

Cost on one NVIDIA L40 (bf16 unless noted, HF transformers `generate`):

| Model | Visual tokens per sample | Images/s, batch 16 | Latency, batch 1, median | Peak memory, batch 16 |
|---|---|---|---|---|
| S1 RGB | 750 | 4.39 | 1.32 s | 12.7 GB |
| S2 | 1,501 | 2.70 | 1.49 s | 15.9 GB |
| S2, FP8 weights | 1,501 | 2.54 | 2.37 s | 12.5 GB |
| S3 | 750 | 3.60 | not measured | 13.4 GB |
| S2, TensorRT-LLM (bf16, CUDA graphs) | 1,516 | 4.56 | 0.51 s | |
| Fast model, TensorRT-LLM (FP8, image preprocessing on the GPU) | 999 | 7.91 | 0.26 s | |

With HF `generate` at batch 1, decoding the 29-token answer takes 85-90% of the time (43 ms per token); the vision
encoder and prefill take 100 ms for S1 and 205 ms for S2. TensorRT-LLM brings decoding to 8.9 ms per token and S2 to
0.51 s per query (first token 283 ms) at the same val accuracy (84.74 vs 84.65, p = 0.82); the TensorRT-LLM rows are
measured on val. FP8 here saves memory (5.2 vs 8.5 GB of weights) but not time: the
transformers FP8 path has no fused kernels.

Lower image resolution, val, without retraining (both models were trained at 1 MP):

| Model, pixel cap | Val Acc@0.5 | Weak light | Visual tokens | Images/s |
|---|---|---|---|---|
| S2, 1 MP | 84.65 | 82.71 | 1,516 | 2.68 |
| S2, thermal image at 250k | 83.61 | 81.61 | 1,006 | 3.62 |
| S2, both images at 500k | 82.09 | 79.52 | 856 | 4.07 |
| S2, both images at 250k | 77.85 | 74.12 | 460 | 5.55 |
| S1 RGB, 1 MP | 81.94 | 79.07 | 758 | 4.28 |
| S1 RGB, 500k | 79.23 | 76.32 | 428 | 5.93 |

The thermal image tolerates a lower resolution far better than the RGB image: at 250k it costs 1.0 point with a
third fewer tokens and stays 1.7 points above RGB alone.

What the comparison does and does not control for:
- The trained baselines in the benchmark paper use 224 x 224 input; this work uses native resolution, capped at
  1,000,000 pixels per image. The zero-shot MLLM rows in the paper also use full resolution.
- The paper trains one model per sub-dataset; the main row trains one model on the union of the three train splits.
  Trained per sub-dataset with the same recipe, S2 stays within a point of the union model and above every
  published number.
- Splits, IoU threshold and subsets follow the benchmark. The test split was read once per model, after all choices
  were made on val. One training seed so far.

## Method

- **Model.** Qwen3.5-4B, thinking off. Images go through its vision tower at native resolution (one token per
  32 x 32 pixels). Boxes are written in Qwen's native format, `{"bbox_2d": [x1, y1, x2, y2]}` on a 0-1000 scale
  relative to the image, and mapped back to pixels before IoU.
- **Fine-tuning.** LoRA r 16, alpha 32, dropout 0.05 on every linear projection of the language model (Gated DeltaNet,
  attention, MLP); vision tower frozen. AdamW, lr 1e-4, cosine with 3% warmup, effective batch 16, 2 epochs
  (3,324 steps), bf16, loss on the answer tokens only, seed 0.
- **S1** shows the model one image (RGB or TIR). **S2** shows both, RGB as image 1 and TIR as image 2, and says the
  box refers to image 1; no architecture change, twice the visual tokens. **S3** keeps the RGB-only token count:
  the TIR image goes through a copy of the vision tower with its own LoRA (r 48) and is added to the RGB token at
  the same position through a learned gate initialised at zero, `z = v_rgb + g * v_tir`.
- **Where thermal is read.** Dropping S2's thermal tokens after LLM layer k without retraining gives val Acc@0.5 of
  79.92 / 80.27 / 81.15 / 84.55 for k = 4 / 8 / 16 / 24 (S2: 84.65, RGB only: 81.94): the model uses the thermal
  tokens in layers 16-23. Training with the thermal image first and dropping it after layer 8 or 16 stayed at
  RGB-only accuracy, as did S3.

Run-by-run details, failed designs and the reasons for each decision are in `docs/notebook.md`.

## Reproduce

Every run used Qwen/Qwen3.5-4B at revision `851bf6e806efd8d0a36b00ddf55e13ccb7b8cd0a` and the dataset
JiawenXi/RGBT-Ground-Dataset at revision `1d465486f730b627db1aa077714846d1267f3c98`; both are pinned in the code
(`thermoground/__init__.py`, `scripts/download.sh`). Hardware: one NVIDIA L40 (48 GB), driver 580.

Environment (Python 3.11, CUDA 12.8 wheels):

    uv venv --python 3.11 .venv
    uv pip install --python .venv/bin/python -r requirements.txt \
        --extra-index-url https://download.pytorch.org/whl/cu128 --index-strategy unsafe-best-match
    scripts/download.sh                 # RGBT-Ground annotations and images into data/rgbt_ground/ (about 10 GB)
    .venv/bin/python -m pytest -q       # split counts, box parsing, coordinate round trip, fusion at init

Training (one GPU with 48 GB; each script logs and saves checkpoints to `runs/<name>/`):

    runs/s1_rgb.sh                      # S1 RGB, about 5 h on an L40
    runs/s1_tir.sh                      # S1 TIR
    runs/s2_rgbt.sh                     # S2, about 10 h
    runs/s3_fused.sh                    # S3 gated thermal residual

Evaluation:

    .venv/bin/python -m thermoground.eval --adapter runs/s2_rgbt/step-3324 --modality rgbt --out runs/s2_rgbt/eval-step3324
    runs/s4_test.sh                     # final checkpoints on the test split
    runs/s4_fp8.sh                      # FP8 export of S2, val and test
    runs/s4_latency.sh                  # batch-1 latency by stage
    runs/s2_early_exit.sh               # S2 with thermal tokens dropped after layer k
    runs/s4_resolution.sh               # lower pixel caps, val

TensorRT-LLM runs from its own environment (Python 3.10; needs `sudo apt install libopenmpi-dev`):

    uv venv --python 3.10 data/venv-trtllm
    uv pip install --python data/venv-trtllm/bin/python -r requirements-trtllm.txt \
        --extra-index-url https://pypi.nvidia.com --extra-index-url https://flashinfer.ai/whl/cu130 \
        --index-strategy unsafe-best-match
    runs/s4_trtllm.sh                   # merged S2 under TensorRT-LLM: val accuracy, batch-1 latency

Every number above comes from the `metrics.json` or `latency.json` these commands write.

## Weights

Not published yet.

## Layout

    thermoground/  data.py (loader)  prompts.py (prompts, box format)  train.py  eval.py
                   fusion.py (S3 fusion, early exit)  export.py (merge, FP8)  latency.py
    runs/          one script per run; outputs in runs/<name>/ (not tracked)
    scripts/       download, smoke test, zero-shot sweep
    tests/
    docs/          notebook.md (every run and decision), reading.md, writeup.md
