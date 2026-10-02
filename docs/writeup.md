# RGB-thermal grounding with a small open VLM: two images beat token-level fusion

## Abstract

We fine-tune Qwen3.5-4B with LoRA for RGB-thermal visual grounding on RGBT-GroundBench. Showing the model the RGB
and thermal (TIR) images as two separate images in one prompt reaches test Acc@0.5 of 88.50 / 87.79 / 83.22 on
RefFLIR / RefM3FD / RefMFAD, 11.7 to 15.6 points above the best published number for each sub-dataset, with the
largest margins at night (testB, +8.3 to +16.5) and on small objects (testC, +20.5 to +23.3). Three designs that keep
the RGB-only token count, a gated per-token thermal residual and two "early exit" variants that drop the thermal
tokens inside the language model, end at RGB-only accuracy. Dropping thermal tokens from the trained two-image model
shows why: the model reads them in layers 16 to 23 of 32.

## 1. Task and protocol

Input: an RGB image, a co-registered TIR image and one referring expression; output: one box. RGBT-GroundBench has
three sub-datasets (train / val / test instances: RefFLIR 7,000 / 608 / 2,104; RefM3FD 3,604 / 168 / 3,776; RefMFAD
16,000 / 1,256 / 4,244) and three test subsets: testA (normal-size objects, normal or strong light), testB (weak or
very weak light) and testC (objects under 1% of the image). The metric is Acc@0.5, the share of predictions with
IoU >= 0.5; an answer that does not parse counts as wrong. All design choices were made on val, where the weak-light
group stands in for testB; the test split was read once per final model.

## 2. Models

All models start from Qwen3.5-4B (revision 851bf6e): a vision transformer whose 2x2 merger turns each 32 x 32 pixel
area into one token in the language model's embedding space, and a 32-layer language model in which every fourth
layer is full attention and the others are Gated DeltaNet. Images enter at native resolution, capped at 1 MP
(about 760 tokens per image on average). The answer is Qwen's native `{"bbox_2d": [x1, y1, x2, y2]}` on a 0-1000
scale, mapped back to pixels. LoRA (r 16, alpha 32) covers every linear projection of the language model; the vision
tower is frozen. One model is trained on the union of the three train splits for 2 epochs (3,324 steps, effective
batch 16, lr 1e-4, cosine), seed 0.

- **S1**: one image, RGB or TIR.
- **S2**: RGB as image 1 and TIR as image 2; the prompt says the box refers to image 1. No architectural change;
  twice the visual tokens.
- **S3 residual**: the TIR image passes through a copy of the vision tower with its own LoRA (r 48); each RGB token
  becomes `z = v_rgb + g * v_tir` with the TIR token at the same grid position and a learned 2,560-dim gate `g`
  initialised to zero. Same token count as S1.
- **S3 early exit**: TIR first, RGB second; the TIR tokens are removed from the hidden states after layer k and the
  remaining tokens keep their rotary positions, so RGB and text tokens can absorb thermal information through the
  first k layers only.

## 3. Results

**Test.** S2 beats the best published number in all 12 cells (Table 1 in the README; the published references are
RGBT-VGNet trained at 224 px and zero-shot GLM-4.6V and Qwen3-VL-Plus at full resolution). Acc@0.7 is
74.24 / 80.06 / 75.97 against 53.85 / 62.18 / 55.16 for RGBT-VGNet. Against our own RGB-only model, thermal adds
+2.70 overall, +4.11 on testB and +4.09 on testC (paired McNemar, all p < 1e-17). TIR alone matches RGB alone on
RefFLIR (83.70 vs 83.65) and beats it at night on RefFLIR and RefM3FD.

**Fine-tuning dominates.** Zero-shot, the same 4B model scores 67.8 on val with RGB and 67.1 with both images; after
LoRA, RGB alone reaches 81.9. Most of the gap to published results comes from adapting a native-resolution VLM to
the task; thermal then adds a consistent 2.7 points, concentrated where RGB is weak.

**Token-level fusion fails.** On val (Acc@0.5, all / weak light): S1 RGB 81.94 / 79.07, S2 84.65 / 82.71, S3
residual 81.15 / 77.97. Seven earlier pilots that computed the correction with an MLP on `[v_rgb ; v_tir]` never left the RGB-only level:
behind a zero gate every gradient into the MLP is scaled by the gate, and those gradients fell below AdamW's epsilon;
a zero-initialised output layer learned but did not help. The direct residual learned (it led RGB by 2.0 points at step 800, p = 0.002)
but its gate settled at a mean of 0.034 and the gain was gone by step 1,600. A fixed per-channel gate cannot weight
thermal more when the RGB image is dark, which attention over separate tokens can. The RGB-TIR misalignment is
small (median 3 to 4 px, an eighth of a token), so registration is not the cause. On test, S3 equals S1 RGB
(+0.09, p = 0.67). This matches reports that additive fusion before the language model loses to concatenation at
small budgets (DualVision, arXiv 2604.18829; SpatialStack, arXiv 2603.27437).

**Where thermal is read.** Removing S2's thermal tokens after layer k, without retraining, gives val Acc@0.5 of
79.92 / 80.27 / 81.15 / 84.55 for k = 4 / 8 / 16 / 24, against 84.65 at k = 32. Up to layer 16 the whole thermal
gain is lost; from layer 24 nothing is lost on val (p = 0.88), though on test the layer-24 drop costs 0.45 points
(p = 0.001). Training with the drop does not move this point earlier: thermal-first early exit at k = 8 and k = 16
reached 76.77 and 77.66 at step 800, level with RGB alone (77.46) and below S2 (80.07).

## 4. Cost

On one L40 with HF transformers, S2 runs at 2.70 samples/s (batch 16) and 1.49 s per query (batch 1), against 4.39
samples/s and 1.32 s for RGB alone. At batch 1, decoding the 29-token answer is 85 to 90% of the latency (43 ms per
token, mostly per-step overhead); the second image adds 165 ms, 104 ms of it in vision encoding and prefill. FP8 weights (block
scales, with the Gated DeltaNet gate projections kept in bf16) cost 0.33 points on test (p = 0.03) and save 3.3 GB,
but are not faster without fused kernels. Under TensorRT-LLM with CUDA graphs the same S2 weights answer in
0.51 s at batch 1 (8.9 ms per answer token) with unchanged val accuracy (84.74, p = 0.82 against HF). A plain four-number answer would take 17 tokens instead of 28. Lowering the
pixel cap at inference without retraining shows that thermal needs less resolution than RGB: with the thermal image
at 250k pixels S2 keeps 83.61 on val (-1.0, p = 0.04) with a third fewer tokens and stays 1.7 points above RGB alone,
while capping both images at 500k only matches RGB alone at full resolution.

## 5. Limitations

One training seed, with about one point of run-to-run variation from non-deterministic GPU kernels; one model for
all three sub-datasets where the benchmark trains one per sub-dataset; native resolution where the trained
baselines use 224 px. Latency was measured on a data-centre GPU (L40), not on edge hardware.

## 6. Reproducibility

Every number above is produced by a script in `runs/` and recorded with its configuration in `docs/notebook.md`; the
base model and dataset revisions are pinned; `requirements.txt` lists the exact environment.
