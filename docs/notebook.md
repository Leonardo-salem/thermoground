# Notebook

## 2026-09-29 15:20  storage and environment
config: 100 GiB volume mounted at data/ (fstab by UUID, nofail); HF cache in data/hf; .venv/ and runs/ on the root disk
result: dataset 10.4 GB and the five sweep models 59.7 GB go on the volume (about 28 GiB left); root keeps about 60 GB free
decision: nothing on /ephemeral (wiped on shutdown). The paper's baseline checkpoints (254 GB) are not downloaded; the published numbers are the reference.
notes: torch 2.10.0+cu128, because causal-conv1d 1.7.0 has prebuilt cp311 wheels only up to torch 2.10. Checked that Qwen3.5 linear-attention layers bind to fla (chunk and fused-recurrent gated delta rule) and causal_conv1d, not the torch reference paths.

## 2026-09-29 15:45  annotations and loader
config: thermoground/data.py on data/rgbt_ground/rgbtvg_{flir,m3fd,mfad}/*.pth
result: records are [file, {height, width}, [x, y, w, h], expression, lighting, size, crowded, scene, weather, occlusion]. Lighting codes 1/2/3/4 = very weak / weak / normal / strong light (matches the per-condition files). Counts match the paper for train/val/test and testA/B/C on all three sub-datasets. No instance or image overlap between train, val and test.
decision: box = [x, y, x + w, y + h] in original pixels. Test records are the union of test.pth and the testA/B/C files, with a subsets list, because the testA/testB files contain 18 instances that test.pth lacks (4 FLIR testA, 8 FLIR testB, 6 MFAD testB; all on test images) and the paper scores each file on its own. Val night proxy: weak + very weak light (FLIR 114/608, M3FD 45/168, MFAD 749/1256).
notes: testA/testB files are an older 6-field format; testC equals obj_size/test_SS.

## 2026-09-29 16:05  eval protocol
config: thermoground/eval.py, greedy decoding, max 128 new tokens, images capped at 1,000,000 pixels (min 65,536)
decision: a hit is IoU >= 0.5, as in the benchmark code (utils/eval_utils.py); the paper text says "exceeds". Predictions are clamped to the image, as the benchmark clamps to [0, 1]. The parser takes the first four-number list after "bbox_2d" (plain JSON, fenced JSON, or a list of objects); anything else counts as a miss. Answers that do not parse within 128 tokens are generated again with 1024 tokens.
result: smoke on 64 random val samples, Qwen3.5-4B RGB+TIR: 4/64 answers were prose cut off at 128 tokens (MFAD, weak light); with the retry, parse 100%, Acc@0.5 64.1 -> 68.8. Batch 16 vs batch 1 on 16 val samples: boxes differ by at most 1 unit of 1000 in a coordinate (bf16), so left padding through the Gated DeltaNet layers is fine.
notes: prefill dominates: about 5 s per batch of 16 MFAD RGB+TIR samples (about 2,000 tokens each); decode about 50 ms per step.

## 2026-09-29 16:15  box coordinates of Qwen3.5
config: Qwen3.5-4B zero-shot, RGB only, 64 random FLIR val samples
result: the same answers scored as absolute pixels: Acc@0.5 0.0; scored as 0..1000 relative: Acc@0.5 59.4, Acc@0.7 40.6, parse 100%. 35/64 answers had a coordinate above the 640 px image width.
decision: all boxes in prompts, answers and training targets are 0..1000 relative to image width and height (the native format of Qwen3.5 and Qwen3-VL), not absolute pixels of the resized image. The processor's resize to multiples of 32 then does not enter the box mapping; the round-trip test covers original pixels to 0..1000 and back.
notes: zero-shot answers come as a fenced list with a "label" that repeats the expression, which makes decoding slow (about 60 tokens per answer).

## 2026-09-29 16:50  related work and numbers to beat
config: literature check of the benchmark paper v2 (Tables 4, 7, 8, 9 and supplementary), Thermo-VL (2605.21882), and papers citing 2512.24561
result: Thermo-VL reports no RGBT-Ground numbers (VQA on its own bench, Molmo-7B); no other paper reports on the benchmark. Best published test Acc@0.5 per cell (T4 = trained, 224 px; T9 = MLLM zero-shot, original resolution):

| | test | testA | testB | testC |
|---|---|---|---|---|
| RefFLIR | 76.76 GLM-4.6V (T9) | 93.64 GLM-4.6V (T9) | 71.84 Qwen3-VL-Plus (T9) | 58.68 GLM-4.6V (T9) |
| RefM3FD | 75.03 GLM-4.6V (T9) | 94.64 OneRef-B RGB (T4) | 80.75 RGBT-VGNet (T4) | 57.36 GLM-4.6V (T9) |
| RefMFAD | 67.58 RGBT-VGNet (T4) | 91.52 HiVG-L RGB (T4) | 64.80 RGBT-VGNet (T4) | 51.73 GLM-4.6V (T9) |

Val Acc@0.5 best: RGBT-VGNet 75.33 / 73.21 / 68.31. Test Acc@0.7 best: RGBT-VGNet 53.85 / 62.18 / 55.16.
decision: for the SOTA claim, compare against this per-cell table, not only against RGBT-VGNet and GLM-4.6V. On testB, RefFLIR's reference is Qwen3-VL-Plus 71.84; on testC it is GLM-4.6V on all three.
notes: the paper's MLLM prompt and box parsing are not described anywhere (paper, supplementary, repo, issues). Illumination codes in the supplementary are 0-3; the released files use 1-4 with the same order. Small object = box area under 1% of the image. RGBT-VGNet trains one model per sub-dataset at 224 px; the authors confirm all reported numbers use 224x224.

## 2026-09-29 18:05  fine-tuning recipe research (for S1-S3 pilots)
config: literature and tool defaults for LoRA SFT of Qwen-VL on grounding, overfitting, vision-tower unfreezing, augmentation, RL after SFT, small objects, RGB-T fusion in MLLMs
result: our defaults (LoRA r16/a32 on all LLM linears incl. GDN, lr 1e-4, batch 16) sit in the middle of published recipes (Qwen3-VL finetune, LLaMA-Factory, ms-swift Qwen3.5: lr 1e-4, 1-3 epochs, 0..1000 boxes). On domain-shifted grounding one SFT epoch gives large gains (RSGround-R1 2601.21634: +23-25 pts); most of the gain comes in epoch 1. No public per-epoch REC curve at our data size. The benchmark code itself turns off horizontal flip (left/right in expressions). GRPO with continuous IoU reward after SFT: +0.2 to +2 in-domain (Perception-R1 2504.07954, VLM-R1 2504.07615), more on Acc@0.7 and harder cases; thinking mode costs ~14 pts on REC. DualVision 2604.18829: per-token adaptive addition of a second modality lost to two-image token concatenation (85.6 vs 87.2), so S2 is a strong bar for S3.
decision: S1 runs follow the fine-tune protocol (smoke, ~500-step pilot, full val every ~0.5 epoch, best-by-val kept). Gate and checkpoint comparisons use a paired McNemar test on the same val samples: the 95% interval at ~75% accuracy is about +-1.9 overall, +-2.4 MFAD, +-3.4 FLIR, +-6.5 M3FD (168 samples). No flip or hue/saturation augmentation.
notes: candidates after the S1 baseline, one at a time and logged: merger trained at 1e-5; LoRA lr 2e-4; TIR vision-tower LoRA r48 at 1e-5-2e-5 (planned in S3 anyway); pixel cap 1.3M so MFAD (1.23M px) stays native, and FLIR upscaling (both change the 1M-pixel rule, so they need an explicit decision); GRPO with IoU reward after the final SFT (outside the stage plan). Log mean signed box-centre error vs y on val (Qwen3-VL issue 721 reports boxes drifting up after SFT). For seeds: set_seed before model load and get_peft_model; TRITON_CACHE_AUTOTUNING=1 with a fixed cache dir.

## 2026-09-29 18:40  s0 zero-shot sweep on val
config: scripts/zeroshot.sh (eval.py, greedy, batch 16, 1M-pixel cap, unparsed answers retried with 1024 tokens)
result: val Acc@0.5 (2,032 instances). Weak = weak + very weak light (908), normal = normal + strong (1,124). Peak memory for the Qwen3.5 rows was measured afterwards on four MFAD batches of 16 (the heaviest inputs), for the Qwen3-VL rows on the full run.

| model | input | all | FLIR | M3FD | MFAD | weak | normal | all Acc@0.7 | parse % | samples/s | vis tokens | peak GB |
|---|---|---|---|---|---|---|---|---|---|---|---|---|
| Qwen3.5-2B | RGB | 67.22 | 61.84 | 71.43 | 69.27 | 64.54 | 69.40 | 55.36 | 99.9 | 3.76 | 758 | 7.0 |
| Qwen3.5-2B | RGB+TIR | 68.11 | 63.82 | 71.43 | 69.75 | 65.31 | 70.37 | 56.79 | 100.0 | 2.98 | 1516 | 9.9 |
| Qwen3.5-4B | RGB | 67.81 | 67.11 | 73.81 | 67.36 | 63.00 | 71.71 | 56.05 | 99.9 | 2.63 | 758 | 12.5 |
| Qwen3.5-4B | RGB+TIR | 67.13 | 64.97 | 75.60 | 67.04 | 63.22 | 70.28 | 55.41 | 100.0 | 1.43 | 1516 | 15.7 |
| Qwen3.5-9B | RGB | 69.54 | 69.24 | 77.38 | 68.63 | 65.64 | 72.69 | 57.68 | 99.6 | 2.27 | 758 | 21.9 |
| Qwen3.5-9B | RGB+TIR | 69.54 | 68.75 | 75.00 | 69.19 | 66.41 | 72.06 | 57.82 | 99.2 | 1.50 | 1516 | 25.3 |
| Qwen3-VL-4B | RGB | 69.14 | 67.76 | 75.60 | 68.95 | 65.64 | 71.98 | 58.27 | 100.0 | 2.77 | 758 | 17.4 |
| Qwen3-VL-4B | RGB+TIR | 68.80 | 67.93 | 73.81 | 68.55 | 64.76 | 72.06 | 57.04 | 99.2 | 1.60 | 1516 | 21.7 |

Paired exact McNemar tests on the same 2,032 instances: Qwen3-VL-4B vs Qwen3.5-4B +1.33 (RGB, p=0.046), +1.67 (RGB+TIR, p=0.022); Qwen3.5-2B RGB+TIR vs 4B RGB +0.30 (p=0.75); 4B RGB+TIR vs RGB -0.69 (p=0.21); 9B vs 4B RGB +1.72 (p=0.012).
decision: base model Qwen3.5-4B. The rule needs another model of at most 5B to beat it by 2+ points overall; Qwen3-VL-4B is ahead by 1.3-1.7 (significant but under the margin), the 2B by 0.3. Qwen3-VL-8B was dropped from the sweep (user's call): it cannot be the base model and the 9B row already shows the zero-shot gain from size. S0 gate: tests pass, table here, base chosen; next S1.
notes: zero-shot, the second (thermal) image does not help any model (weak-light accuracy moves by under 1 point). Every model is weaker on weak light than on normal light by 5-9 points. Qwen3.5 zero-shot answers repeat the expression as a label, which makes decode about 3x longer than a bare box.

## 2026-09-29 19:45  s1 training script and smoke tests
config: thermoground/train.py, scripts/smoke.sh (64 train samples, 30 steps, eval on 64 val samples); LoRA r16/a32/dropout 0.05 on all 216 LLM linears (GDN in_proj_qkv/z/a/b and out_proj, attention q/k/v/o, MLP), 32.5M trainable; lr 1e-4 cosine, 3% warmup, AdamW wd 0, clip 1.0, batch 4 x accum 4, gradient checkpointing, seed 0
result: smoke rgb: loss 0.65 -> 0.37 -> 0.19 at steps 10/20/30, parse 100%, Acc@0.5 65.6 on the 64 val samples. Smoke tir: loss 0.29 at step 30, parse 100%, Acc@0.5 57.8. Speed on the smoke mix 9.6 -> 6.7 s/step, peak memory 21.5 -> 11.2 GB after the three changes below.
decision: (1) micro-batches come from one sub-dataset each, shuffled across sub-datasets, so FLIR rows (~400 tokens) are not padded to MFAD length (~1,050); (2) left padding, so every answer sits at the end of its row and logits are computed only for the answer window (logits_to_keep); loss equals the full-logits loss on a test batch (1.17227 both); (3) bf16 autocast with PEFT input casting disabled: LoRA weights stay fp32 for AdamW, compute in bf16; 14% faster per MFAD micro-batch, losses within bf16 rounding. Profiling before (3) showed ~30% of CUDA time in fp32 elementwise casts, scales and adds of the adapters. Gradient checkpointing stays on: without it an MFAD micro-batch of 4 runs out of 48 GB.
notes: per the fine-tune protocol, adapters are saved every 200 steps and all kept (130 MB each, fp32); full val eval every 200 steps in epoch 1 and every 400 in epoch 2, instead of CLAUDE.md's every-500/keep-2/epoch-end, so the best checkpoint can be picked on val. No resume support yet.

## 2026-09-29 20:30  s1 rgb pilot (steps 0-400)
config: runs/s1_rgb_pilot.sh (full-run config, lr schedule over 2 epochs = 3,324 steps, stopped at 400; val every 200)
result: loss 0.46 (step 50) -> 0.41 (200) -> 0.44 (400); grad norm 0.4-0.8; lr warmup to 1e-4 by step 100; 5.9-6.6 s/step; peak 11.5 GB (16.7 GB with the in-training eval). Val Acc@0.5 (vs zero-shot 67.81):

| step | all | FLIR | M3FD | MFAD | weak | normal | small (<1% area) | all Acc@0.7 | parse |
|---|---|---|---|---|---|---|---|---|---|
| 200 | 72.29 | 71.55 | 79.17 | 71.74 | 67.84 | 75.89 | 61.12 | 60.58 | 100 |
| 400 | 73.72 | 73.19 | 76.19 | 73.65 | 70.04 | 76.69 | 63.24 | 62.50 | 100 |

Step 400 vs zero-shot: paired McNemar p = 2e-12 overall; every cell up, all significant except M3FD (p = 0.39, 168 samples). IoU median 0.82; 328/2,032 answers have IoU 0 (wrong object). Mean signed box-centre error under 0.6% of the image in every vertical third, so no drift.
decision: the pilot is healthy (masking, coordinates, parse, curves, drawn boxes all checked); run the full 2 epochs. Two speed changes before it: val eval merges the adapter into the bf16 weights (standalone) or runs under bf16 autocast (in training), 11.1 -> 7.8 min per full val, same accuracy (72.44 merged vs 72.29 in training at step 200); and batch 2 x accum 8 without gradient checkpointing, 0.435 -> 0.327 s per MFAD sample, peak 25.7 GB, same smoke curve.
notes: drawn failures are mostly wrong-instance picks among similar objects (a white car next to the described one; "the cyclist appears small" answered with a small distant pedestrian). Already above the paper's best val numbers on M3FD (76.2 vs 73.2) and MFAD (73.7 vs 68.3), below on FLIR (73.2 vs 75.3).

## 2026-09-29 22:00  second literature search for results on the benchmark
config: arXiv title/abstract and full-text web search, Google Scholar cited-by, OpenReview (2026-27 venues), GitHub code and forks, Hugging Face, Sota2, Chinese sources, authors' later work
result: no paper, repo, model card or leaderboard reports new RGBT-GroundBench results; the benchmark paper (v2) remains the only source. Six citing papers mention it in related work only. Sota2 lists the paper's v1 numbers. Related RGB-T/infrared grounding work (RGBX-R1, RIS-FUSION on M3FD with its own referring masks, RT-RMOT) uses other data or tasks and is not comparable.
decision: the per-cell table from the 16:50 entry stays the reference for the SOTA claim.
notes: the authors confirmed in repo issue #4 that all trained numbers use 224x224 input; in the same issue a user reproduced about 68 Acc@0.5 on RefM3FD against the paper's 73.

## 2026-09-30 03:00  s1 rgb-only, full run
config: runs/s1_rgb.sh (LoRA r16/a32/dropout 0.05 on all LLM linears, lr 1e-4 cosine over 2 epochs = 3,324 steps, 3% warmup, batch 2 x accum 8, no gradient checkpointing, seed 0); 4.3-4.9 s/step, 4 h 15 min of training plus 13 val evals of ~10 min
result: val Acc@0.5 per eval step (zero-shot 67.81 / 67.11 / 73.81 / 67.36 / 63.00 / 71.71 / 56.05):

| step | all | FLIR | M3FD | MFAD | weak | normal | all Acc@0.7 |
|---|---|---|---|---|---|---|---|
| 200 | 73.72 | 70.89 | 77.98 | 74.52 | 69.49 | 77.14 | 62.16 |
| 400 | 75.54 | 73.03 | 77.38 | 76.51 | 72.25 | 78.20 | 63.68 |
| 600 | 77.02 | 74.18 | 80.36 | 77.95 | 73.68 | 79.72 | 64.96 |
| 800 | 77.46 | 74.34 | 79.17 | 78.74 | 74.56 | 79.80 | 65.50 |
| 1000 | 79.38 | 76.64 | 79.76 | 80.65 | 76.21 | 81.94 | 67.57 |
| 1200 | 79.23 | 75.49 | 77.98 | 81.21 | 76.76 | 81.23 | 66.49 |
| 1400 | 79.82 | 78.45 | 78.57 | 80.65 | 77.20 | 81.94 | 67.37 |
| 1600 | 79.38 | 77.30 | 78.57 | 80.49 | 76.32 | 81.85 | 67.77 |
| 2000 | 81.40 | 78.29 | 81.55 | 82.88 | 79.52 | 82.92 | 69.64 |
| 2400 | 81.79 | 79.28 | 81.55 | 83.04 | 79.07 | 83.99 | 69.69 |
| 2800 | 82.19 | 79.44 | 82.14 | 83.52 | 79.19 | 84.61 | 70.18 |
| 3200 | 81.99 | 79.77 | 80.95 | 83.20 | 79.52 | 83.99 | 70.13 |
| 3324 | 82.19 | 79.77 | 82.74 | 83.28 | 79.41 | 84.43 | 70.37 |

Final vs zero-shot (paired McNemar): all p = 1e-57, FLIR 1e-14, M3FD 0.004, MFAD 9e-43, weak light 5e-31; small objects (<1% area) 73.59 vs 55.75; normal-size 95.28 vs 86.21. Parse 100% at every eval. 205/2,032 answers with IoU 0 (wrong object), down from 336 at step 200. No vertical box drift (mean signed centre error under 0.2% of the image).
decision: S1-rgb checkpoint = step 3324 (ties step 2800 on Acc@0.5, higher Acc@0.7 and M3FD). Gate for rgb passed (above zero-shot on all three sub-datasets, all significant). The plateau rule checked at 800/1200 did not trigger: 1000 vs 800 p=0.001, 1200 vs 800 p=0.006; 2000 vs 1400 p=0.006, so the second epoch with decaying lr added about 2 points. Next: S1 tir with the same config.
result (deployed form): eval.py with the step-3324 adapter merged into the bf16 weights: Acc@0.5 81.94 (FLIR 78.95 / M3FD 82.14 / MFAD 83.36, weak 79.07, normal 84.25), Acc@0.7 70.67, parse 100%; 4.28 samples/s at batch 16, 758 visual tokens per sample, peak 16.0 GB. 5 of 2,032 answers differ from the in-training eval (merge rounding); the merged number is the one carried to S4.
result (TIR-only zero-shot baseline for the tir gate): Acc@0.5 55.81 (FLIR 61.84 / M3FD 57.14 / MFAD 52.71, weak 52.97, normal 58.10), Acc@0.7 43.36, parse 99.9%.
notes: peak memory crept from 26 GB to 44 GB over the run (allocator growth with variable image sizes plus in-training evals); S2 doubles the image tokens, so it needs gradient checkpointing or batch 1. Val numbers from checkpoint selection are slightly optimistic; test stays untouched until S4.

## 2026-09-30 04:10  s1 tir pilot (steps 0-400)
config: runs/s1_tir_pilot.sh (S1 rgb config on the thermal image only, stopped at 400); smoke first (loss 0.72 -> 0.44 -> 0.28 over 30 steps, parse 100%)
result: val Acc@0.5 (TIR zero-shot in brackets): step 200 66.78; step 400 69.19 (55.81): FLIR 76.81 (61.84), M3FD 70.83 (57.14), MFAD 65.29 (52.71), weak 65.53 (52.97), small objects 56.81 (45.88); Acc@0.7 55.71; parse 100%. Loss 0.53 -> 0.47, grad norm 0.4-0.5.
decision: healthy; full run (runs/s1_tir.sh) started 04:08.
notes: on FLIR, thermal alone beats RGB alone at the same step (76.81 vs 73.03 at step 400), consistent with its many night frames; on MFAD RGB is far ahead (76.51 vs 65.29). RGB-TIR registration looks fine: for answers on the right object (IoU >= 0.3) the mean box-centre offset of TIR predictions is under 2 px on every sub-dataset, the same as RGB; an apparent +1-2% horizontal shift over all answers comes from wrong-object answers only. So the S3 assumption that RGB and TIR token grids align holds at the level we can measure.

## 2026-09-30 11:00  s1 tir-only, full run
config: runs/s1_tir.sh (S1 rgb config on the thermal image only; expandable_segments allocator); 4.5-4.8 s/step
result: val Acc@0.5 per eval step (TIR zero-shot 55.81 / 61.84 / 57.14 / 52.71 / 52.97 / 58.10 / 43.36):

| step | all | FLIR | M3FD | MFAD | weak | normal | all Acc@0.7 |
|---|---|---|---|---|---|---|---|
| 200 | 66.83 | 74.84 | 67.86 | 62.82 | 62.56 | 70.28 | 53.49 |
| 400 | 69.73 | 75.82 | 70.83 | 66.64 | 67.07 | 71.89 | 56.50 |
| 600 | 70.67 | 76.81 | 72.02 | 67.52 | 67.51 | 73.22 | 56.20 |
| 800 | 71.36 | 77.47 | 69.05 | 68.71 | 68.61 | 73.58 | 57.97 |
| 1000 | 72.64 | 77.80 | 70.24 | 70.46 | 70.26 | 74.56 | 59.01 |
| 1200 | 73.33 | 78.29 | 72.62 | 71.02 | 70.04 | 75.98 | 59.30 |
| 1400 | 73.57 | 78.78 | 70.83 | 71.42 | 72.25 | 74.64 | 59.74 |
| 1600 | 74.46 | 79.61 | 72.62 | 72.21 | 71.81 | 76.60 | 60.78 |
| 2000 | 75.59 | 80.76 | 73.21 | 73.41 | 73.13 | 77.58 | 62.16 |
| 2400 | 76.13 | 79.77 | 75.60 | 74.44 | 73.24 | 78.47 | 63.19 |
| 2800 | 76.43 | 81.58 | 76.19 | 73.96 | 73.57 | 78.74 | 62.94 |
| 3200 | 76.62 | 81.09 | 77.38 | 74.36 | 74.01 | 78.74 | 63.78 |
| 3324 | 76.48 | 81.25 | 76.19 | 74.20 | 73.57 | 78.83 | 63.83 |

Step 3324 merged into bf16 (eval.py): Acc@0.5 76.23 (FLIR 81.41 / M3FD 75.60 / MFAD 73.81, weak 73.24, normal 78.65), Acc@0.7 63.44, parse 100%, 4.42 samples/s, 758 visual tokens, peak 16.0 GB. Final vs TIR zero-shot (paired McNemar): all p = 1e-85, every sub-dataset p < 1e-6; small objects 65.28 vs 45.88.
decision: S1-tir checkpoint = step 3324 (step 3200 is 3 samples higher on Acc@0.5, not significant; same rule as S1 rgb). S1 gate passed for both runs. Next S2.
notes: RGB vs TIR on the same val samples (merged S1 models): RGB right only 236, TIR right only 120; "either right" oracle 87.84 overall vs 81.94 for RGB (FLIR 89.31, M3FD 88.10, MFAD 87.10, weak light 86.56 vs 79.07). That 6-point oracle gap is the headroom for S2/S3. On FLIR the TIR model beats the RGB model (81.41 vs 78.95); on MFAD RGB is far ahead (83.36 vs 73.81). Peak training memory stayed at 30.7 GB with expandable_segments (RGB run crept to 44 GB without it).

## 2026-09-30 13:25  s2 rgb+tir as two images: smoke and pilot (steps 0-400)
config: train.py --modality rgbt (only change: the modality choice); batch 1 x accum 16 without gradient checkpointing (MFAD, two images: 0.588 s/sample and 25.5 GB; checkpointing at batch 2: 0.863 s/sample, 11.6 GB; no checkpointing at batch 2: 41.5 GB, too close to 48 GB with in-training evals). Batch 1 is below the plan's 2-4 per device; effective batch stays 16.
result: smoke: loss 0.57 -> 0.34 -> 0.12 over 30 steps, parse 100%. Pilot val Acc@0.5 (S1 rgb at the same step in brackets): step 200 77.02 (73.72), step 400 79.04 (75.54): FLIR 80.43 (73.03), M3FD 78.57 (77.38), MFAD 78.42 (76.51), weak 77.20 (72.25), small objects 70.01; Acc@0.7 68.11; parse 100%. 8.8-9.1 s/step; val eval 15 min (twice the image tokens).
decision: healthy; full run (runs/s2_rgbt.sh) started about 12:20, ended about 23:45.

## 2026-10-01 00:05  s2 rgb+tir as two images, full run
config: runs/s2_rgbt.sh (S1 config with --modality rgbt, batch 1 x accum 16, no gradient checkpointing); 8.7-9.1 s/step, about 8 h of training plus 13 val evals of 15 min
result: val Acc@0.5 per eval step:

| step | all | FLIR | M3FD | MFAD | weak | normal | all Acc@0.7 |
|---|---|---|---|---|---|---|---|
| 200 | 77.31 | 79.28 | 78.57 | 76.19 | 75.22 | 79.00 | 66.19 |
| 400 | 78.15 | 79.28 | 78.57 | 77.55 | 75.99 | 79.89 | 67.27 |
| 600 | 79.08 | 79.44 | 79.17 | 78.90 | 76.43 | 81.23 | 67.91 |
| 800 | 80.07 | 81.25 | 81.55 | 79.30 | 77.75 | 81.94 | 68.26 |
| 1000 | 80.81 | 80.92 | 78.57 | 81.05 | 78.30 | 82.83 | 69.78 |
| 1200 | 81.89 | 83.39 | 81.55 | 81.21 | 79.30 | 83.99 | 70.77 |
| 1400 | 81.64 | 82.89 | 81.55 | 81.05 | 79.52 | 83.36 | 70.62 |
| 1600 | 83.42 | 85.53 | 81.55 | 82.64 | 80.95 | 85.41 | 72.59 |
| 2000 | 83.46 | 85.53 | 82.14 | 82.64 | 81.83 | 84.79 | 72.98 |
| 2400 | 84.35 | 85.03 | 82.14 | 84.32 | 82.71 | 85.68 | 73.57 |
| 2800 | 84.65 | 86.18 | 80.95 | 84.39 | 82.27 | 86.57 | 74.75 |
| 3200 | 84.89 | 86.18 | 82.74 | 84.55 | 82.82 | 86.57 | 74.75 |
| 3324 | 84.65 | 85.86 | 82.74 | 84.32 | 82.38 | 86.48 | 74.90 |

Step 3324 merged into bf16 (eval.py): Acc@0.5 84.65 (FLIR 85.69 / M3FD 83.93 / MFAD 84.24, weak 82.71, normal 86.21), Acc@0.7 74.80, parse 100%; 2.68 samples/s at batch 16 (S1 rgb 4.28), 1,516 visual tokens per sample (S1 758), peak 19.2 GB. Against S1 rgb on the same samples (paired McNemar): all +2.71 (106 gained, 51 lost, p=1e-5), FLIR +6.74 (p=3e-6), M3FD +1.79 (p=0.65), MFAD +0.88 (p=0.20), weak light +3.64 (p=2e-4), normal +1.96 (p=0.02).
decision: S2 checkpoint = step 3324 (step 3200 is 5 samples higher, not significant; same rule as S1). Gate passed: at or above S1 rgb overall and higher on weak light, both significant. Per the plan's note: S2 already clears every test target on val by a clear margin (FLIR 85.69 vs 76.76, M3FD 83.93 vs 75.03, MFAD 84.24 vs 67.58), with the val/test caveats in the 16:15 2026-09-30 analysis; S3 still runs, it is the contribution. S3 plan: val every 400 steps, ablations on a 1-epoch schedule (logged 2026-09-30).
notes: the thermal image helps most on FLIR (+6.7, many night frames) and in weak light; MFAD gains little over RGB. Twice the tokens costs 37% of throughput (4.28 -> 2.68 samples/s): the cost S3 is meant to remove.

## 2026-10-01 01:40  s3 fusion module and smoke test
config: thermoground/fusion.py: z = v_rgb + g * mlp([v_rgb ; v_tir]) on the merged visual tokens (h = 2560), mlp = Linear(5120, 2560) -> GELU -> Linear(2560, 2560), g a 2560-vector initialised to zero. TIR runs through a deep copy of the vision tower with LoRA r48 (alpha 96, dropout 0.05) on every linear layer including the merger; the RGB tower is untouched. The fusion wraps Qwen3_5Model.get_image_features, so the LLM gets one token per RGB patch group (758 per sample on average, as S1 rgb; S2 1,516). train.py --modality fused --init-adapter: the LLM LoRA starts from the S1 rgb adapter (step 3324) and keeps training.
result: tests/test_fusion.py: with the S1 rgb adapter, logits on a val batch are bit-identical before and after attaching the fusion (g = 0), and change once g != 0; only TIR LoRA, mlp and g are trainable; save/load round-trips. Smoke (64 samples, 30 steps, batch 2 x accum 8, no gradient checkpointing): loss 0.29 -> 0.12 -> 0.03, parse 98.4% on 64 val samples; 71.7M trainable parameters (LLM LoRA 32.5M, TIR LoRA, mlp, g); 7.3 s/step on the smoke mix (S1 rgb 5.0, S2 9.2 on the same mix); peak 35.6 GB.
decision: S3 starts from the S1 rgb model, as the init test requires (the LLM LoRA gets 2 epochs in S1 plus 2 here; S2 had 2 from scratch, noted as a fairness caveat for the S2/S3 comparison). Fusion parameters use fp32 master weights and run under bf16 autocast like the LoRA. Main run: 2 epochs, val every 400 steps, checkpoints every 200; ablations later on a 1-epoch schedule.
notes: fusion checkpoints store only the trainable part (TIR LoRA, mlp, g) in fusion.safetensors next to the LLM adapter; eval.py merges both LoRAs for speed.

## 2026-10-01 03:50  s3 pilot v1: fusion stalls behind the zero gate
config: runs/s3_fused_pilot.sh (from S1 rgb step 3324; lr 1e-4 for LLM LoRA and fusion alike; stopped at 400)
result: val Acc@0.5 82.19 at init (= S1 rgb) -> 78.20 at step 200 -> 80.66 at step 400; loss 0.37-0.39; 6.6-6.9 s/step; peak 40.9 GB with the in-training eval. Gate: mean |g| 0.00035 (step 200) -> 0.00058 (step 400). Gradient check on the step-400 state (two batches): g 2e-4, LLM LoRA 1e-4, fusion mlp 1e-7 (29% below AdamW eps 1e-8), TIR LoRA 3e-9 (93-95% below eps); |g * delta| 1e-5 against |v_rgb| 0.1, i.e. the fusion contributed nothing.
decision: two changes, both from this evidence: (1) the fusion module gets its own AdamW group with eps 1e-16 (gradients behind a zero gate are scaled by g, so most of them sat below the default eps and the TIR LoRA and mlp barely moved); (2) the LLM LoRA continues from S1 rgb at lr 1e-5 instead of re-warming to 1e-4, which knocked the trained adapter down 4 points. Fusion lr stays 1e-4; g still starts at zero, so the init test holds. Smoke with both: mean |g| 0.0009 after 30 steps (v1: 0.0004 after 200), TIR LoRA |B| 4e-4 after 30 steps (v1: 4.6e-4 after 200), loss 0.35 -> 0.29, parse 100%. Next: pilot v2 (runs/s3_fused_pilot2.sh).
notes: a known failure mode of zero-initialised gates trained with Adam; the init-equality property costs a slow start unless the downstream parameters are optimised scale-free.

## 2026-10-01 04:40  s3 pilot v2: no damage, but the gate stays shut
config: runs/s3_fused_pilot2.sh (LLM LoRA lr 1e-5 from S1 rgb; fusion lr 1e-4, AdamW eps 1e-16); stopped after the step-400 checkpoint
result: val Acc@0.5 at step 200: 81.89 (S1 rgb start 82.19; 22 gained, 28 lost: no change). Mean |g| 0.00097 (step 200) -> 0.00136 (step 400), max 0.0084; TIR LoRA |B| 1.2e-3 -> 1.7e-3; mlp weight std unchanged (0.0083 / 0.0116). Loss 0.35-0.37.
decision: the lower LLM lr removed the 4-point drop of v1. The fusion learns about 3x faster than in v1 but g grows roughly linearly and would end near 0.01, while the correction only matters at |g * delta| around 0.01 against |v_rgb| about 0.1. Pilot v3: fusion lr 1e-3 (new modules; g still starts at zero), everything else as v2.

## 2026-10-01 05:30  s3 pilot v3: fusion lr 1e-3 is unstable
config: runs/s3_fused_pilot3.sh (as v2 but fusion lr 1e-3 for TIR LoRA, mlp and g); stopped at step 200
result: loss 0.36 until warmup ended (step 100), then 0.46 (110) -> 0.85 (120) and stuck at 0.79-0.82 through step 200. At step 200: mean |g| 0.0088 (max 0.065), TIR LoRA |B| 8.4e-3, mlp weight std 0.0083 -> 0.0147 and 0.0115 -> 0.0178.
decision: Adam moves each weight by about lr per step regardless of gradient size; the mlp weights are ~0.01, so lr 1e-3 changes them ~10% per step and the fusion corrupts the RGB tokens once g opens. Only g (from 0 to ~0.1) needs the large lr. New option --gate-lr; pilot v4: TIR LoRA and mlp 1e-4, g 1e-3, eps 1e-16, LLM 1e-5. Smoke: loss 0.35 -> 0.31 -> 0.27, mean |g| 0.0085 after 30 steps (v2: 0.0009), mlp std unchanged.

## 2026-10-01 06:00  s3 pilot v4 flat; move the zero from g to the mlp output layer
config: runs/s3_fused_pilot4.sh (LLM 1e-5; TIR LoRA and mlp 1e-4; g 1e-3; eps 1e-16)
result: loss stable 0.34-0.37 (one grad-norm spike 4.2 at step 400, clipped). Val Acc@0.5 82.48 (step 200), 81.99 (step 400) vs 82.19 at start: 23 gained, 27 lost at 400, no change. Mean |g| 0.0066 -> 0.0081, TIR LoRA |B| 1.25e-3 -> 1.28e-3, mlp weights unchanged.
decision: with g = 0 at init, every gradient into the mlp and the TIR LoRA is scaled by g, so they get no usable signal and g has no consistent direction to grow in; four pilots (v1-v4) never moved off the S1 rgb start. Deviation from the plan's "g initialised to zero": new option --fusion-zero out puts the zero in the mlp's output layer (weights and bias) and starts g at one. The function at init is the same (init test parametrised over both variants, both pass), but the output layer's gradient is upstream x hidden activations from the first step, as with LoRA's B = 0 and ControlNet's zero convolutions. The zero-g variant stays available; the plan's g-init ablation becomes zero gate vs zero output layer. Smoke (v4 settings + zero out): loss 0.33 -> 0.26 -> 0.19 vs 0.35 -> 0.31 -> 0.27 with zero g; output-layer |W| 3.8e-4 after 30 steps. Pilot v5 next.

## 2026-10-01 06:50  s3 pilot v5 flat; train S3 from the base model instead
config: runs/s3_fused_pilot5.sh (v4 + zero-init mlp output layer, g = 1); stopped after the step-200 eval
result: val Acc@0.5 81.84 at step 200 (S1 rgb start 82.19; 25 gained, 32 lost). Output-layer |W| 0 -> 5.5e-4, g 0.90-1.03, mean 0.96; loss 0.36.
decision: the fusion now learns but cannot move the result while the LLM LoRA sits near the converged S1 rgb solution at lr 1e-5: the fusion can only inject thermal information in a form the fixed LLM already reads, and the low loss (0.35) gives weak gradients. S3 is now trained from the base model exactly like S1 and S2 (fresh LLM LoRA, lr 1e-4, 2 epochs), with the fusion (zero output layer) learning from step 1. This also removes the S2/S3 fairness caveat (same budget from the same start); the identity-at-init test still holds. Pilot: runs/s3_scratch_pilot.sh; compare with S1 rgb and S2 at the same steps (S1: 73.72 / 75.54, S2: 77.31 / 78.15 at 200 / 400).

## 2026-10-01 07:55  s3 from scratch (v6): no better than RGB alone
config: runs/s3_scratch_pilot.sh (base model, fresh LLM LoRA lr 1e-4, fusion with zero output layer, fusion lr 1e-4, g lr 1e-3, eps 1e-16)
result: val Acc@0.5 at steps 200 / 400 (S1 rgb, S2 at the same steps): 74.16 / 74.80 (73.72 / 75.54; 77.31 / 78.15). FLIR 73.03 / 73.03 (S1 70.89 / 73.03; S2 79.28 / 79.28). Losses track S1 rgb. Output-layer |W| 7.2e-4 -> 1.0e-3, g 0.89-1.06, TIR LoRA |B| 8e-4 -> 1.1e-3.
decision: after six pilots the per-token fusion as specified adds nothing measurable within 400 steps. Remaining suspect: scale. The merged tokens are ~0.1 in magnitude, so the mlp's hidden activations and its output layer's gradients are small and the correction stays ~1% of the tokens. Pilot v7 adds a LayerNorm on the mlp input (--fusion-norm; init identity kept, test passes); smoke: output-layer |W| 3.5e-4 after 30 steps. Judge at step 200 against S1 73.72 / S2 77.31. If v7 is not clearly above S1, stop S3 work and ask the user (plan: stop and wait when a stage keeps failing after real changes).

## 2026-10-01 08:50  s3 pilot v7 (input LayerNorm): worse; S3 paused
config: runs/s3_scratch_norm_pilot.sh (v6 plus LayerNorm on the fusion mlp input); stopped after the step-200 eval
result: val Acc@0.5 at step 200: 72.44 (FLIR 70.72 / M3FD 75.60 / MFAD 72.85, weak 67.73) vs S1 rgb 73.72, S2 77.31, v6 74.16. Loss 0.448 vs 0.427 (S1) and 0.429 (v6).
decision: S3 work paused for a decision by the user (plan: stop and wait when a stage keeps failing after real changes). Seven pilots: v1 re-warmed lr damages S1 rgb (82.2 -> 78.2); v2 Adam eps fix, fusion still inert; v3 fusion lr 1e-3 unstable (loss 0.36 -> 0.8); v4 gate lr 1e-3, flat (82.0); v5 zero output layer from S1 rgb, flat (81.8); v6 from scratch, at or below S1 rgb (74.8 vs 75.5 at step 400); v7 input LayerNorm, below S1 rgb (72.4 vs 73.7 at step 200). The fusion mechanics work (tests pass, parameters learn), but no variant has turned thermal into a measurable gain at RGB-only token count, while S2 gains +3.6 at step 200 with the same budget.
notes: consistent with DualVision (2604.18829), where per-token adaptive addition of the second modality lost to two-image concatenation. Options for the user: (1) S2 as the main model and S3 as a documented negative result; (2) S2 with the thermal image at reduced resolution (fewer extra tokens); (3) a different token-preserving fusion (e.g. thermal residual added directly, local cross-attention), more GPU time.

## 2026-10-01 09:45  s3 pilot v8: direct thermal residual works
config: runs/s3_add_pilot.sh (user's call after v7: one more design): z = v_rgb + g * v_tir, g a zero-initialised 2560-vector, no mlp; TIR through its own vision-tower copy with LoRA r48; from the base model, fresh LLM LoRA lr 1e-4; TIR LoRA 1e-4; g 1e-3; fusion eps 1e-16; 52.1M trainable
result: val Acc@0.5 step 200: 73.18 (S1 73.72, S2 77.31); step 400: 77.81 (FLIR 77.30 / M3FD 77.98 / MFAD 78.03, weak 75.00) vs S1 75.54 and S2 78.15 at the same step. Paired McNemar at step 400: vs S1 rgb +2.27 (76 gained, 30 lost, p=9e-6); vs S2 -0.34 (110 gained, 117 lost, p=0.69). Gate: mean g +0.011 -> +0.019, 81% -> 86% positive, max |g| 0.084. Loss at step 200 0.418 (S1 0.427, S2 0.424).
decision: the S3 design becomes the direct gated thermal residual (the plan's fusion with the mlp replaced by the identity on v_tir): at RGB-only token count (758) it matches S2 (1,516) at step 400 within noise. Why it works where the mlp versions did not: the gate's gradient is the thermal token itself, which the LLM already reads, instead of the output of an untrained mlp. Full S3 run (runs/s3_fused.sh) started. Earlier in the morning the user approved a thermal early-exit prefix as the next S3 design; that and an RGB+RGB two-image control move to after this run as paper comparisons.
notes: research (SpatialStack 2603.27437 on Qwen3.5, DualVision 2604.18829, Eagle 2408.15998) found additive fusion before the LLM failing at small budgets; their additions combined untrained transforms of a second encoder, ours adds a gated copy of the same tower's output.

## 2026-10-01 11:00  s3 full run crashed (CUDA OOM at step ~835); restarted
config: runs/s3_fused.sh, first attempt (kept as runs/s3_fused_oom/, untracked)
result: val Acc@0.5 at step 400: 76.62 (S1 75.54, S2 78.15; v8 pilot 77.81 with the same recipe and seed); at step 800: 79.38 (FLIR 78.12 / M3FD 80.95 / MFAD 79.78, weak 76.98) vs S1 77.46 (S3 +1.92: 102 gained, 63 lost, p=0.003) and S2 80.07 (-0.69, p=0.39). Then CUDA OOM in a training forward at step ~835 with 46.5 GB allocated.
decision: a leak check (train step -> in-training eval -> train step, 3 rounds) showed allocated memory flat at 9.7 GB, so not a leak. The micro-batch at step 840 holds an MFAD expression of 7,288 characters: a few annotations are run-on generated text (train: 37 over 400 characters, max 7,522; val: 3, max 9,414; median 80, p99 ~200). Fix (PR #36): expressions capped at 600 characters in the prompt, for training and eval. This also explains the S1 rgb peak-memory creep (26 -> 44 GB): the peak recorded the rare long batches. S3 restarted from scratch with the same seed and settings.
notes: the step-400 gap between two runs of the same recipe and seed (77.81 vs 76.62, p=0.035 paired) shows run-to-run noise of about a point from non-deterministic bf16/Triton kernels; main S2/S3 numbers should get a second seed.

## 2026-10-01 14:20  s3 full run at step 1600: level with RGB alone, run continues
config: runs/s3_fused.sh (restart after the OOM fix; same recipe and seed)
result: val Acc@0.5 at steps 400 / 800 / 1200 / 1600: 76.38 / 79.43 / 78.30 / 79.77; S1 rgb 75.54 / 77.46 / 79.23 / 79.38; S2 78.15 / 80.07 / 81.89 / 83.42. At 1600: FLIR 76.97 / M3FD 80.36 / MFAD 81.05, weak 76.54, Acc@0.7 67.67. Paired vs S1 rgb: +51 / -43, p=0.47 (weak 76.54 vs 76.32, p=0.87). Paired vs S2: +52 / -126, p=3e-8 (weak -4.4, p=1.5e-5; FLIR -8.6). Gate g mean 0.0336 at both 1200 and 1600, 92% positive, max 0.124.
decision: rule agreed with the user beforehand: stop S3 at step 1600 if it is at or below S1 rgb at the same step (79.38), else finish the run. 79.77 is above it, so the run continues to the end (~18:40). The margin is within run-to-run noise. The early lead over RGB alone (+1.9 at step 800, p=0.003) has gone, the gate stopped growing after step 1200, and passing the S3 gate (>= 84.65 overall, > 82.71 weak) would need about +5 over the next 1,700 steps. Next after the run: merged eval and gate check, then the S2 drop-thermal-after-layer-k diagnostic and the thermal-first early-exit pilot (feat/early-exit).
notes: thermal helps S3 on M3FD and MFAD (+1.8 / +0.6 vs RGB) but not on FLIR, where S2's gain is largest (+8.2 over S1 rgb). Not a registration problem: the global RGB-TIR shift (phase correlation of edge maps, 60 val pairs per sub-dataset) has a median of 4.0 / 4.2 / 3.2 px for FLIR / M3FD / MFAD, an eighth of a 32 px token. Open hypothesis: g is one fixed vector for all tokens and images, so S3 cannot lean on thermal more when the RGB is dark, which S2 can do through attention.

## 2026-10-01 18:45  s3 full run (gated thermal residual): gate failed
config: runs/s3_fused.sh (z = v_rgb + g * v_tir, 2 epochs from the base model, seed 0)
result: val Acc@0.5 at steps 400 / 800 / 1200 / 1600 / 2000 / 2400 / 2800 / 3200 / 3324: 76.38 / 79.43 / 78.30 / 79.77 / 80.51 / 81.35 / 81.45 / 80.86 / 81.15. Merged eval at step 3324: 81.15 (FLIR 79.11 / M3FD 80.36 / MFAD 82.25, weak 77.97), Acc@0.7 69.73, parse 100%; 758 visual tokens, 3.64 samples/s, 13.4 GB peak (S1 rgb 4.28 samples/s; S2 2.68 samples/s with 1,516 tokens). Paired at step 3324 against the in-training evals: S1 rgb 82.19 (+32 / -53, p=0.03), S2 84.65 (+48 / -119, p=4e-8); weak 78.08 vs 79.41 and 82.38. Gate g mean 0.034 from step 1200 on.
decision: S3 gate failed (needs >= 84.65 overall and > 82.71 weak). The residual led RGB alone early (+1.9 at step 800) and matched S2 at step 400, but the gate settled at a small fixed value and the lead was gone by step 1600. This run is kept as the token-preserving fusion baseline for the paper. Next: the drop-thermal-after-layer-k diagnostic on the final S2 model (runs/s2_early_exit.sh), then the thermal-first early-exit pilot.
notes: the extra cost of S3 over RGB alone is the second vision-tower pass (3.64 vs 4.28 samples/s); the LLM sees the same 758 tokens.

## 2026-10-01 19:35  where S2 reads thermal: drop the thermal tokens after layer k, no training
config: runs/s2_early_exit.sh (final S2 model, merged; thermal tokens dropped after LLM layer k, other tokens keep their positions; k must be past layer 3, the first attention layer, because generate() reads the cached length there)
result: val Acc@0.5 / weak / FLIR / samples/s for k = 4, 8, 16, 24, 32 (= S2): 79.92 / 77.53 / 74.34 / 3.28; 80.27 / 77.97 / 74.84 / 3.22; 81.15 / 79.07 / 76.48 / 3.05; 84.55 / 82.60 / 85.53 / 2.87; 84.65 / 82.71 / 85.69 / 2.68. Paired vs S2: p = 2e-15, 2e-14, 8e-11, 0.88 (k = 24: 20 gained, 22 lost). k = 16 is level with S1 rgb (81.94, p=0.18); k = 4 and 8 are below it.
decision: S2 reads the thermal tokens in layers 16-23; through layer 15 they add nothing the answer uses, and without them the model falls to RGB-only level or below (it was never trained to answer without them). Dropping them after layer 24 is free: same accuracy, 7% faster. This does not predict the thermal-first design, where RGB tokens follow the thermal ones and can absorb them in the early layers, and where the drop is trained. Pilot at k = 8 next, as planned; k = 16 if 8 cannot match S2.

## 2026-10-01 19:52  resume check and smoke for the early-exit pilot
config: scripts/smoke.sh trgb --early-exit 8 --batch-size 1 --grad-accum 16 --no-grad-ckpt --save-every 10; run A uninterrupted, run B killed after the step-20 save and restarted with --resume
result: smoke: loss 0.70 / 0.42 / 0.21 at steps 10 / 20 / 30, parse 100% on 64 val, 7.6 s/step (0.48 s/sample; S2 0.59), 19.2 GB peak. Resume: A-B adapter distance 0.12 / 0.34 / 0.60 at steps 10 / 20 / 30, so 0.21 of drift over 10 steps without a resume and 0.26 with one, against a 10-step update of 0.91; a lost optimizer state or a wrong data order would show up at the scale of the update.
decision: resume merged (PR #42); full runs from now on use --resume and are restarted by re-running their script. Pilot launched: runs/s3_ee8_pilot.sh.
notes: after pkill -TERM the training process kept its 20 GB on the GPU until a DataLoader worker it left behind (parent PID 1, blocked in poll) was killed. After stopping a run, check for leftover workers before launching the next one.

## 2026-10-01 21:57  s3 early-exit pilot, k = 8: level with RGB alone
config: runs/s3_ee8_pilot.sh (thermal first, thermal tokens dropped after layer 8, fresh LLM LoRA, batch 1 x 16, 800 steps)
result: val Acc@0.5 at steps 400 / 800: 75.98 / 76.77 (S1 rgb 75.54 / 77.46, S2 78.15 / 80.07). At 800: FLIR 74.01 / M3FD 77.38 / MFAD 78.03, weak 73.90; paired vs S1 rgb +80 / -94 (p=0.32), vs S2 +60 / -127 (p=1e-6). Loss at 800: 0.398 (S1 rgb 0.403, S2 0.378). 7.2 s/step (S2 8.7), 19.8 GB peak (S2 25.3).
decision: k = 8 fails: within the first 8 layers the RGB and text tokens do not pick up what S2 gets from thermal, even with training. Next k = 16 (runs/s3_ee16.sh), launched as the full 2-epoch run with --resume and stopped at step 400 or 800 if it is not ahead of RGB alone, so a good start needs no restart. Ablations move to after S4 (user's call); a result that would change the final model, such as k, is settled before S4.
notes: if k = 16 also stays at RGB level, the order is the next suspect (thermal first, box on image 2); the control is thermal first with no drop.

## 2026-10-02 00:15  s3 early exit, k = 16: level with RGB alone; S3 stopped for a decision
config: runs/s3_ee16.sh (thermal first, thermal tokens dropped after layer 16; full-run settings with --resume, stopped after the step-800 eval as planned)
result: val Acc@0.5 at steps 400 / 800: 76.33 / 77.66 (S1 rgb 75.54 / 77.46, S2 78.15 / 80.07). At 800: FLIR 75.82 / M3FD 79.76 / MFAD 78.26, weak 75.66; paired vs S1 rgb +101 / -97 (p=0.83), vs S2 +57 / -106 (p=1.5e-4). Loss at 400 / 800: 0.429 / 0.392 (S1 rgb 0.423 / 0.403, S2 0.412 / 0.378). 7.9 s/step, 21.7 GB peak.
decision: k = 16 fails like k = 8. Third S3 design in a row at RGB-only level after the residual run and the k = 8 pilot, so S3 stops here for the user's decision (plan: stop and wait when a gate keeps failing after real changes). Checkpoints up to step 800 kept in runs/s3_ee16/; re-running the script resumes from step 800.
notes: at step 400 the k = 16 loss is above RGB alone although thermal is visible for 16 layers, so the thermal-first order (box on image 2, RGB positions shifted past the thermal image) may cost as much as the drop. Across the three designs, the only token-saving change that kept S2's accuracy is the training-free drop after layer 24 (84.55 vs 84.65, 7% faster).

## 2026-10-02 00:40  S3 closed; S2 is the final model; S4 started
config: user's decision after three S3 designs at RGB-only accuracy (options in docs/status.md of 00:15)
decision: S2 is the final model, run with the thermal tokens dropped after LLM layer 24 (val 84.55 vs 84.65 without the drop, p=0.88, 2.87 vs 2.68 samples/s). The S3 designs (gated residual, early exit at k = 8 and 16, the layer diagnostic) go into the write-up as analysis; ablations after S4. S4 test eval: runs/s4_test.sh, final checkpoints at step 3324 for every model, as pre-set (S2's best val step was 3200, 84.89 vs 84.65, within noise). eval.py gained --split test with per-subset metrics (PR #46).

## 2026-10-02 13:30  s4 test results
config: runs/s4_test.sh (final checkpoints, step 3324, test split read once per model; 10,124 instances in test.pth plus 18 that only testA/testB list)
result: test Acc@0.5, test / testA / testB / testC:

| model | RefFLIR | RefM3FD | RefMFAD | tokens | img/s |
|---|---|---|---|---|---|
| S2, thermal dropped after layer 24 (final) | 87.64 / 96.18 / 85.16 / 77.69 | 87.39 / 98.21 / 88.12 / 77.27 | 82.92 / 94.55 / 80.83 / 74.61 | 1501 | 2.66 |
| S2 | 88.50 / 96.54 / 86.88 / 79.13 | 87.79 / 98.21 / 89.03 / 77.92 | 83.22 / 94.68 / 81.32 / 75.04 | 1501 | 2.70 |
| S1 rgb | 83.65 / 95.34 / 74.84 / 70.87 | 84.19 / 97.32 / 81.99 / 71.70 | 82.40 / 93.66 / 80.59 / 74.10 | 750 | 4.39 |
| S1 tir | 83.70 / 94.03 / 81.88 / 72.21 | 79.66 / 94.24 / 86.56 / 64.61 | 72.48 / 89.73 / 70.43 / 60.14 | 750 | 4.54 |
| S3 residual | 83.94 / 95.70 / 76.09 / 70.76 | 84.27 / 97.40 / 82.18 / 72.08 | 82.40 / 93.92 / 80.26 / 74.17 | 750 | 3.60 |
| best published per cell | 76.76 / 93.64 / 71.84 / 58.68 | 75.03 / 94.64 / 80.75 / 57.36 | 67.58 / 91.52 / 64.80 / 51.73 | | |
| RGBT-VGNet (224 px) | 72.43 / 89.64 / 69.22 / 52.53 | 74.89 / 94.16 / 80.75 / 55.52 | 67.58 / 91.29 / 64.80 / 51.18 | | |

Acc@0.7 (test): final 74.10 / 79.69 / 76.11, S2 74.24 / 80.06 / 75.97 (RGBT-VGNet 53.85 / 62.18 / 55.16). Parse 100% for all models. Paired on test.pth: S2 vs S1 rgb +2.70 (p=8e-24; testB +4.11, testC +4.09); S2 vs S1 tir +8.53; S3 residual vs S1 rgb +0.09 (p=0.67); final vs S2 -0.45 (p=0.001; testB -0.79, testC -0.69).
decision: every S2-based model beats the best published number in all 12 cells, at Acc@0.5 and at Acc@0.7. The final model stays as fixed before the test read (S2 with the layer-24 drop), but S2 without the drop is the main row of the write-up: on test the drop costs 0.45 points (val showed no loss), and its speed gain is gone in this run (2.66 vs 2.70 img/s) because the drop needs equal-size images per batch and M3FD's test sizes are mixed, so its batches are small.
notes: the S3 result transfers exactly: level with RGB alone on test as on val. S1 tir equals S1 rgb on RefFLIR overall and beats it at night on RefFLIR and RefM3FD (testB +7.0 / +4.6) but not on RefMFAD (-10.2).

## 2026-10-02 15:05  s4 fp8 export
config: runs/s4_fp8.sh (thermoground/export.py: S2 merged, LLM linear layers in FP8 e4m3 with 128x128 block scales and dynamic activation scaling; vision tower, lm_head and the Gated DeltaNet in_proj_a / in_proj_b kept in bf16)
result: val Acc@0.5 84.15 vs bf16 84.65 (paired +22 / -32, p=0.22), weak 82.60 vs 82.71. Test (read once): 87.64 / 87.39 / 83.22 overall vs bf16 88.50 / 87.79 / 83.22 (paired -0.33, p=0.03); testB -0.14 (p=0.62), testC -0.43 (p=0.11); still above the best published number in all 12 cells. Weights 5.2 vs 8.5 GB, peak 12.5 vs 15.9 GB, 2.54 vs 2.70 samples/s.
decision: FP8 export done; it buys memory, not speed, in transformers (activation quantization and block-scaled matmuls without fused kernels). Speed comes from an inference engine (TensorRT-LLM, vLLM as fallback), next in the speed work with a batch-1 latency profile. Qwen3.5-2B vs 4B is optional, on the user's call after everything else.
notes: the first export also quantized in_proj_a / in_proj_b (32 outputs each, they set the recurrent state's decay and write strength): parse rate 59% and answers back in the base model's code-fence format on 32 val samples. Qwen's FP8 releases keep exactly these in bf16.

## 2026-10-02 15:35  s4 batch-1 latency
config: runs/s4_latency.sh (thermoground/latency.py; 150 val samples, 50 per sub-dataset, one query at a time on the L40, HF transformers generate, adapters merged)
result: median ms (p90 in brackets):

| model | load | preprocess | vision | prefill | decode | per token | total | peak GB |
|---|---|---|---|---|---|---|---|---|
| S1 rgb | 7 | 17 | 31 | 70 | 1190 | 42.6 | 1325 (1423) | 8.8 |
| S2 | 14 | 40 | 64 | 141 | 1231 | 44.1 | 1490 (1585) | 9.0 |
| S2, layer-24 drop | 12 | 45 | 64 | 131 | 1255 | 45.0 | 1535 (1599) | 8.9 |
| S2 FP8 | 11 | 42 | 63 | 114 | 2117 | 75.7 | 2367 (2444) | 5.7 |

All answers are 29 tokens. By sub-dataset, S2 totals 1351 (FLIR, 640 visual tokens) / 1508 (M3FD, 1536) / 1558 (MFAD, 1944).
decision: decoding is 85-90% of the latency and does not depend on the image: 43 ms per token is HF generate's per-step overhead (Python, no CUDA graphs), well above the L40's memory-bandwidth floor of roughly 10 ms per token for 8.5 GB of bf16 weights. The second image costs 165 ms; the layer-24 drop saves 10 ms of prefill and loses it to the extra Python in its forward; FP8 decodes 70% slower without fused kernels. Speed work, in order: (1) an inference engine with CUDA graphs: TensorRT-LLM lists Qwen3_5ForConditionalGeneration (language, image, video; CUDA graph supported), vLLM supports it too; (2) a shorter answer: four numbers with spaces are 17 tokens against 28 for the JSON (Qwen tokenizes digits one by one), so about 40% less decoding; needs a retrain; (3) resolution sweep for vision and prefill.
notes: TensorRT Edge-LLM (Jetson/DRIVE) lists Qwen3.5 only as text-only and Qwen2.5-VL / Qwen3-VL as VLMs; Orin runs FP16, INT8 and INT4 only, no FP8.

## 2026-10-02 17:40  s4 resolution sweep (val, no retraining)
config: runs/s4_resolution.sh (final S2 and S1 rgb, both trained at a 1,000,000-pixel cap; eval with a lower cap for every image, or for the thermal image only; batch 16, HF generate)
result: val Acc@0.5 / weak light / visual tokens per sample / samples/s:

| model, pixel cap | Acc@0.5 | weak | tokens | samples/s | paired vs S2 at 1 MP |
|---|---|---|---|---|---|
| S2, 1 MP (trained) | 84.65 | 82.71 | 1516 | 2.68 | |
| S2, thermal at 250k | 83.61 | 81.61 | 1006 | 3.62 | -1.03, p=0.04 |
| S2, thermal at 65k | 79.72 | 77.20 | 828 | 4.06 | -4.92, p=3e-16 |
| S2, 500k | 82.09 | 79.52 | 856 | 4.07 | -2.56, p=1.5e-6 |
| S2, 250k | 77.85 | 74.12 | 460 | 5.55 | -6.79 |
| S2, 125k | 63.63 | 60.35 | 216 | 7.03 | -21.01 |
| S1 rgb, 1 MP (trained) | 81.94 | 79.07 | 758 | 4.28 | -2.71 |
| S1 rgb, 500k | 79.23 | 76.32 | 428 | 5.93 | -5.41 |
| S1 rgb, 250k | 73.92 | 69.16 | 230 | 7.42 | -10.73 |
| S1 rgb, 125k | 59.50 | 55.40 | 108 | 9.07 | -25.15 |

decision: without retraining, accuracy falls fast below 0.5 MP for both models (both were trained at 1 MP, and testC-like small objects lose their pixels first). Thermal tolerates lower resolution much better than RGB: thermal at 250k costs 1.0 point with a third fewer tokens and stays 1.7 above RGB alone (p=0.006), while all-images at 500k is only level with RGB alone at 1 MP (+0.15, p=0.89) with more tokens. This supports the planned S2 retrain with the thermal image at reduced resolution; training at the lower cap should recover part of the remaining point. At thermal 65k, RefFLIR falls to 74.01, below RGB alone (78.95): the model trained on full-resolution thermal is misled by a coarse one.
notes: at batch 1 the vision encoder and prefill are 15% of the latency, so these token savings matter for memory and batched throughput now, and for latency once decoding is fast (TensorRT-LLM).

## 2026-10-02 17:55  s4 tensorrt-llm
config: runs/s4_trtllm.sh (S2 merged; TensorRT-LLM 1.3.0rc29, PyTorch backend, CUDA graphs up to batch 16, separate environment data/venv-trtllm from requirements-trtllm.txt; val accuracy with the engine's own batching, then batch-1 latency on the same 150 val samples as runs/s4_latency.sh, end to end from the image files)
result: val Acc@0.5 84.74 vs 84.65 with HF (paired +11 / -9, p=0.82; 60% of boxes identical, the rest differ slightly through other kernels), weak 82.82, parse 100%. Throughput 4.56 vs 2.68 samples/s. Batch-1 median: 511 ms vs 1490 ms; first token 283 ms (load, preprocessing, vision and prefill: 259 ms with HF), then 8.9 ms per answer token vs 44. By sub-dataset: 388 / 511 / 563 ms.
decision: the engine removes the decoding overhead: 2.9x lower latency at batch 1 with the same accuracy. The first token is now 55% of the latency, so the next savings are fewer tokens in (thermal at 250k, -510 visual tokens) and out (four plain numbers, 17 instead of 28 tokens, about -95 ms). FP8 under the engine needs a ModelOpt checkpoint; not done.
notes: three setup issues, all fixed in the scripts: export.py now ships the original config (transformers 5.17 writes a vision rope_type "axial" that TensorRT-LLM rejects); FlashInfer's rope kernel compiles at first use, which needs ninja on PATH and, with a CUDA 12.2 system nvcc and a CUDA 13 torch, its prebuilt cu130 kernel cache (flashinfer-jit-cache); OpenMPI from apt.

## 2026-10-02 18:05  m2: S2 with the thermal image at 250k pixels
config: runs/m2_s2_tir250k.sh (S2 recipe, TIR image capped at 250,000 pixels in training and eval with bicubic downscaling; RGB at 1 MP; batch 1 x 16, 2 epochs, val every 400 steps, --resume)
result: smoke (64 samples, 30 steps): loss 0.57 / 0.34 / 0.13, parse 100%, about 1,060 visual tokens per sample on that subset. Full run: loss at steps 10 / 20 0.657 / 0.513 (S2 0.658 / 0.513); 6.3 s/step vs 8.6, peak 19.8 vs 25.3 GB.
decision: run to the end unless it falls clearly behind S2 at step 400 or 800 (S2 78.15 / 80.07). Gate for replacing S2 as the efficient variant: within noise of S2 on val overall and on weak light (paired test, p > 0.05, or ahead).
result (2026-10-02 23:35): val Acc@0.5 at steps 400 / 800 / 1200 / 1600 / 2000 / 2400: 76.67 / 78.64 / 81.05 / 82.97 / 82.53 / 83.76 (S2 78.15 / 80.07 / 81.89 / 83.42 / 83.46 / 84.35; S1 rgb 75.54 / 77.46 / 79.23 / 79.38 / 81.40 / 81.79). At 2400: FLIR 84.38 / M3FD 81.55 / MFAD 83.76, weak 82.05, Acc@0.7 72.79, 1,006 visual tokens; paired vs S2 -0.59 (p=0.33), weak -0.66 (p=0.50), FLIR -0.65 (p=0.70); vs S1 rgb +1.97 (p=0.001), weak +2.97 (p=0.002). The FLIR gap of -3.5 at step 2000 (p=0.003) closed by 2400.
decision: stopped at step 2400 (user's call): S2-level accuracy on val with a third fewer visual tokens is established; the last third of the schedule added +0.3 to +0.4 for S1 and S2. The run resumes from runs/m2_s2_tir250k/last (step 2400) by re-running the script; finish it before using it for the paper's controlled comparison or the test split. Next: the RGB+RGB control.

## 2026-10-02 23:50  m1 control: RGB + RGB as two images
config: runs/m1_rgbrgb.sh (S2 recipe and S2 prompt, image 2 = a copy of the RGB image; batch 1 x 16, 2 epochs, val every 400, --resume)
result: smoke: loss 0.57 / 0.34 / 0.13, parse 100%, 9.2 s/step (S2 8.6-9.1), 24.7 GB peak.
decision: the prompt stays word for word as in S2 (it still calls image 2 thermal), so the only difference from S2 is the pixels of image 2. If the control matches S2, S2's gain comes from the second copy and the extra tokens, not from thermal; if it matches S1 rgb, the gain is thermal.
result (2026-10-03 00:58): val Acc@0.5 at step 400: 76.18 (FLIR 73.36 / M3FD 76.79 / MFAD 77.47, weak 73.90, Acc@0.7 63.88); S1 rgb 75.54 (paired +0.64, p=0.36), S2 78.15 (-1.97, p=0.006; FLIR -5.92, p=0.0003).
decision: stopped at step 400 (agreed beforehand: stop there if the answer is clear). A second RGB copy with S2's token count and prompt adds nothing over RGB alone; S2's gain comes from the thermal content.

## 2026-10-03 01:10  m1 control without training: S2 with the thermal image swapped for an RGB copy
config: runs/m1_s2_thermal_swap.sh (final S2 model, val, image 2 = copy of the RGB image)
result: Acc@0.5 80.31 vs 84.65 with thermal (paired -4.33, p=5e-13) and 81.94 for S1 rgb (-1.62, p=0.006). FLIR 75.49 vs 85.69 (-10.20); MFAD 82.96 vs 84.24; weak light 77.75 vs 82.71.
decision: the trained S2 model relies on the thermal content: without it, it falls below the RGB-only model, most of all on FLIR. Together with the trained RGB+RGB control this answers "is it the extra tokens?" for the paper.

## 2026-10-03 01:25  m1 control: S2 at the benchmark's input scale
config: runs/m1_s2_lowres_input.sh (S2 recipe with both images capped at 65,536 pixels: 224 x 256 for FLIR, 50-56 visual tokens per image, about 110 per sample; batch 4 x 4, effective 16; val at the same cap every 400 steps; --resume)
result: smoke: loss 0.78 / 0.59 / 0.39, parse 100%, 1.6 s/step, 16 GB peak.
decision: separates what the VLM brings from what resolution brings, against baselines trained at 224 x 224. Judged against S2 at 1 MP and the published numbers on val (RGBT-VGNet val 75.33 / 73.21 / 68.31).
result (2026-10-03 03:30): val Acc@0.5 at steps 400 / 800 / 1200 / 1600 / 2000 / 2400 / 2800 / 3200 / 3324: 54.18 / 57.92 / 61.52 / 61.27 / 63.93 / 62.99 / 64.22 / 64.57 / 64.67. Final: FLIR 65.95 / M3FD 64.29 / MFAD 64.09, weak 61.67, Acc@0.7 49.36, parse 100%, about 110 visual tokens per sample, 1.5 s/step. Paired vs S2 at 1 MP (84.65): -19.98 (p=2e-90); vs S1 rgb at 1 MP (82.19): -17.52. Against RGBT-VGNet on val (75.33 / 73.21 / 68.31, trained per sub-dataset at 224 x 224): -9.4 / -8.9 / -4.2.
decision: at the baselines' input scale the VLM recipe loses to the specialist; it is even below the zero-shot 4B model at 1 MP (67.13). The margin over published results comes from the VLM and native resolution together; resolution is the main lever, and the write-up must say so. Consistent with the resolution sweep: RGB needs its pixels (small objects), thermal does not.

## 2026-10-03 03:45  m1: second seed for S2; disk cleanup
config: runs/m1_s2_seed1.sh (S2 recipe, seed 1; batch 1 x 16, 2 epochs, val every 400, --resume)
result: smoke (seed 1): loss 0.55 / 0.30 / 0.10, parse 100%. Root disk was at 22 GB free, below what a 2-epoch run needs on top of the 20 GB limit: deleted the checkpoints (step-*/, last/) of the smoke, pilot and stopped control runs (s1/s2/s3 pilots, s3_fused_oom, s3_ee8_pilot, s3_ee16, m1_rgbrgb), the intermediate checkpoints of m1_s2_lowres_input (step-3324 kept) and the FP8 copy in runs/s4_fp8/fp8 (rebuilt by thermoground.export in a few minutes). Logs, metrics and predictions are kept. 38 GB free after. s3_ee16 and m1_rgbrgb can no longer be resumed.
decision: seed 1 runs the full schedule; its curve and final merged val are compared with seed 0 (84.65) to bound run-to-run variation of the main result.
result (2026-10-03 09:15): val Acc@0.5 seed 1 vs seed 0 at steps 400 / 800 / 1200 / 1600: 76.97 / 79.87 / 82.43 / 83.86 vs 78.15 / 80.07 / 81.89 / 83.42 (paired p = 0.12 / 0.83 / 0.39 / 0.48). At 1600: FLIR 85.20 / M3FD 79.76 / MFAD 83.76, weak 82.49 (seed 0: 80.95); vs S1 rgb +4.48 (p=7e-11), weak +6.17 (p=1e-8).
decision: stopped at step ~1800 (user's call): the two seeds agree within about one point at every eval, so the S2 result is not a lucky seed. Resumable from runs/m1_s2_seed1/last (step 1800); finish it if the paper reports mean and spread of the final numbers. Next: Qwen3-VL-4B, S1 rgb and S2.

## 2026-10-03 09:25  m1: Qwen3-VL-4B, S1 rgb and S2
config: runs/m1_qwen3vl_s1_rgb.sh (batch 2 x 8) and runs/m1_qwen3vl_s2.sh (batch 1 x 16); same recipe as on Qwen3.5-4B (LoRA r16 on every linear layer of the language model, lr 1e-4, 2 epochs), revision pinned
result: smoke (S1 rgb): 33.0M trainable parameters (36 attention layers), loss 1.00 / 0.45 / 0.40, parse 100%, 5.1 s/step on the smoke mix.
decision: a second architecture for the paper's claim that thermal helps a VLM through separate image tokens. Each run is judged at steps 400 and 800 and stopped when the S2-minus-S1 gap is clear. Also the model NVIDIA's Jetson runtime supports as a VLM.
result (2026-10-03 10:02): Qwen3-VL S1 rgb at step 400: val Acc@0.5 75.30 (FLIR 74.18 / M3FD 77.38 / MFAD 75.56, weak 70.93, Acc@0.7 63.63), level with Qwen3.5 S1 rgb at step 400 (75.54, p=0.78). Stopped there as agreed. Qwen3-VL S2 smoke: loss 0.84 / 0.46 / 0.39, parse 100%, 9.1 s/step; launched with --max-steps 400 (extend to 800 only if the S2-minus-S1 gap is unclear at 400).
result (2026-10-03 11:20): Qwen3-VL S2 at step 400: val Acc@0.5 77.12 (FLIR 78.62 / M3FD 77.38 / MFAD 76.35, weak 74.78, Acc@0.7 66.73). Thermal gain on Qwen3-VL (S2 vs S1 rgb, paired, step 400): +1.82 (p=0.011), FLIR +4.44 (p=0.009), weak +3.85 (p=0.0004); on Qwen3.5 at the same step: +2.61, FLIR +6.25, weak +3.74. Qwen3-VL S2 vs Qwen3.5 S2: -1.03 (p=0.19).
decision: the thermal gain carries over to a standard full-attention VLM of the same size, with the same pattern (largest at night and on FLIR). Both Qwen3-VL runs stopped at step 400 (user: no more spend on this model); resumable. Next: the thermal token-budget method.

## 2026-10-03 11:45  m2: thermal token budgets, pilot
config: runs/m2_token_budget.sh (--modality rgbt_budget: S2 recipe, each sample draws a thermal budget from {none, 65k, 250k pixels, full S2 input} with equal probability; none uses the one-image RGB prompt; batch 1 x 16; pilot to step 800; in-training val at full thermal)
result: smoke: loss 0.56 / 0.34 / 0.15, parse 100%, 6.9 s/step (S2 8.7).
decision: the pilot passes if, at full thermal, it stays within noise of S2 at steps 400 / 800 (78.15 / 80.07). After it: val at each fixed budget (none = RGB only, 65k, 250k, full) and with a brightness rule, against S1 rgb and S2.
rules fixed before the step-400 result (2026-10-03 12:10): at full thermal vs S2 at the same step (78.15 / 80.07): within noise or better -> continue to 800; -1 to -2 at 400 -> continue to 800 and judge there; more than 2 below S2 at 800 (p < 0.05) -> one change and a new pilot: budget weights none 10% / 250k 45% / full 45%; RGB-only mode far below S1 rgb -> re-balance the other way. After step 800: val at each fixed budget and with a brightness rule. The method is worth keeping if the brightness rule stays within about 1 point of S2 with 30-40% fewer thermal tokens on average and RGB-only mode stays near S1 rgb; if it does not beat simply using the 250k thermal cap everywhere (83.76 at step 2400, -0.6 vs S2), report that and keep the 250k model as the efficient variant.
result (2026-10-03 14:12): full-thermal val at steps 400 / 800: 77.31 / 80.46 (S2 78.15 / 80.07; p=0.19 / 0.53). Step-800 adapter at each fixed budget (runs/m2_token_budget_evals.sh, merged): none 77.90 (S1 rgb at 800: 77.46), 65k 77.56, 250k 79.33, full 80.31; weak light 75.55 / 74.67 / 77.31 / 78.41; thermal tokens 0 / 71 / 248 / 758 per sample. Policies scored offline (thermoground/budget.py, each sample's answer taken from the run its budget selects; brightness = mean RGB luminance): darkest 25% -> 250k, rest none: 79.04 with 61 thermal tokens (vs none +1.13, p=0.002; vs fixed 250k -0.30, p=0.57; vs full -1.28, p=0.026); darkest 25% -> full, rest none: 79.18 with 199 tokens (vs full -1.13, p=0.023); dataset light label -> full: 79.18 with 393 tokens. Only 73% of the darkest quarter are weak-light images (45% overall).
decision: partial success against the rules fixed beforehand. One model serves every budget, and its RGB-only mode equals S1 rgb. Dark-only thermal at 250k keeps half the thermal gain with 8% of the thermal tokens and matches the 250k cap everywhere at a quarter of its tokens, but no rule stays within one point of full thermal while saving 30-40% (all large savings cost 1.1-1.3 points, significant). Mean brightness is a weak night detector. A full run and a better darkness signal are deferred with the paper; next: the shorter answer format.
notes: 65k thermal is no better than none; the budget model at step 800 still needs full-resolution thermal for the last point, as the low-res run did early in training.

## 2026-10-03 15:00  m2: shorter answer format, pilot
config: runs/m2_plain_answer.sh (S2 recipe, answers as four plain numbers "x1 y1 x2 y2" on the 0 to 1000 scale, prompt "Reply with only the four box coordinates x1 y1 x2 y2."; parser accepts an answer of exactly four numbers; pilot to step 800)
result: smoke: loss 0.92 / 0.56 / 0.19, parse 100%, answers like "327 549 350 626".
decision: rules set before the result: keep the format if val Acc@0.5 at steps 400 / 800 is within noise of S2 (78.15 / 80.07) and the parse rate stays at 100%; then measure batch-1 latency (HF and TensorRT-LLM) against S2's 29-token answers.
result (2026-10-03 18:10): val Acc@0.5 at steps 400 / 800: 79.13 / 80.46 (S2 78.15 / 80.07; paired p = 0.085 / 0.54), weak light 77.20 / 78.41, Acc@0.7 at 800 69.29 (S2 68.26), parse 100%. Batch-1 latency (runs/m2_plain_answer_latency.sh, 150 val queries, median): HF generate 1013 ms vs 1490 ms with JSON (decode 733 vs 1231 ms; 18 vs 29 new tokens; 43 ms per token either way); TensorRT-LLM 395 ms vs 511 ms (first token 287 vs 283 ms; 7.0 vs 8.9 ms per token; 16 vs 27 tokens), 4.69 samples/s; its val accuracy 80.22 matches the HF eval of the same model (paired p=0.36).
decision: the plain answer keeps S2's accuracy and cuts batch-1 latency by 32% (HF) and 23% (TensorRT-LLM); it becomes the default answer format for the efficient model. Combined with the 250k thermal cap (about 500 fewer prefill tokens) the first token should drop as well. Paper TODO for the answer format can be filled from this entry.

## 2026-10-03 18:30  m2: FP8 inside TensorRT-LLM
config: runs/m2_fp8_trtllm.sh (S2 final, exported with thermoground.export --fp8: block-scaled e4m3 weights, the original config plus a quantization block naming every unquantized layer in full, as in Qwen's FP8 releases; TensorRT-LLM 1.3.0rc29 on the L40)
result: val Acc@0.5 84.35 vs 84.74 in bf16 under TensorRT-LLM (paired +22 / -30, p=0.33), weak light 82.60 vs 82.82; batch-1 median 451 ms vs 511 ms (first token 271 vs 283 ms, 6.9 vs 8.9 ms per answer token), 5.15 vs 4.56 samples/s.
decision: FP8 runs on the L40 (Ada) and gives 12% lower latency and 13% more throughput at the same accuracy. With the plain answer and the 250k thermal cap the estimate is about 0.33 to 0.37 s per query. Per-sub-dataset S2 (8 to 10 GPU hours) skipped for now: the user has no GPU budget; the paper states the protocol difference as a limitation.

## 2026-10-14 17:40  m1: per-sub-dataset S2 (the benchmark's protocol)
config: runs/m1_s2_per_dataset.sh (train.py and eval.py take --datasets; S2 recipe per sub-dataset: 2 epochs over its train split = 450 / 875 / 2,000 steps for RefM3FD / RefFLIR / RefMFAD, val on its own val split every 400 steps; each final model reads its own test split once)
result: smoke (RefM3FD, 64 samples): loss 0.55 / 0.36 / 0.19, parse 96.9%.
decision: the strict comparison with RGBT-VGNet, which trains one model per sub-dataset; the union model stays the main result. GPU budget: about 10 hours of the user's 100.
result (2026-10-14 18:52): RefM3FD, 450 steps at 7.3 s, 1 h 20 min with the test read. Val Acc@0.5 86.31 / 85.71 at steps 400 / 450, parse 100%. Test Acc@0.5 87.71 / 97.73 / 88.39 / 78.19 (test / A / B / C), Acc@0.7 80.40. Union S2 87.79 / 98.21 / 89.03 / 77.92, paired p = 0.89 / 0.29 / 0.44 / 0.75 (98 vs 101 discordant). RGBT-VGNet 74.89 / 94.16 / 80.75 / 55.52.
result (2026-10-14 20:23): RefFLIR, 874 steps at 5.3 s, 1 h 30 min with the test read. Val Acc@0.5 81.74 / 85.03 / 85.03 at steps 400 / 800 / 874. Test 87.60 / 95.94 / 87.03 / 77.89, Acc@0.7 73.34. Union S2 88.50 / 96.54 / 86.88 / 79.13, paired p = 0.09 / 0.38 / 1.00 / 0.25 (48 vs 67). RGBT-VGNet 72.43 / 89.64 / 69.22 / 52.53.
notes: RefMFAD runs at 9.6 s/step (largest images) and its val eval takes 11 min, so the item ends near 03:15 UTC instead of 02:00. Val at steps 400 / 800 / 1200: 78.26 / 82.40 / 82.88 (weak light 77.70 / 81.04 / 81.17); the union run at the same steps: 77.55 / 79.30 / 81.21, after seeing fewer RefMFAD samples.
result (2026-10-15 03:07): RefMFAD, 2,000 steps at 9.6 s, 6 h 45 min with five val evals (11 min each) and the test read. Val Acc@0.5 at steps 400 / 800 / 1200 / 1600 / 2000: 78.26 / 82.40 / 82.88 / 84.32 / 84.95 (weak light 77.70 / 81.04 / 81.17 / 82.78 / 83.71; union S2 final 84.32 / 82.51). Test 83.95 / 94.30 / 82.30 / 76.34, Acc@0.7 76.67. Union S2 83.22 / 94.68 / 81.32 / 75.04, paired p = 0.04 / 0.69 / 0.05 / 0.02 (126 vs 95). RGBT-VGNet 67.58 / 91.29 / 64.80 / 51.18.
decision: under the benchmark's protocol S2 gets 87.60 / 87.71 / 83.95 overall (union 88.50 / 87.79 / 83.22): -0.90 / -0.08 / +0.73, each under the 1-point noise level, with opposite signs on RefFLIR and RefMFAD. Neither protocol is better; the union model stays the main row (one model, cheaper to ship) and the per-sub-dataset row goes next to it. Margin over RGBT-VGNet trained the same way: +15.2 / +12.8 / +16.4 overall, +17.8 / +7.6 / +17.5 on testB. Total GPU time for the item: 9.6 h (17:31 to 03:07 UTC).

## 2026-10-15 08:48  m1: second S2 seed stays at step 1800
config: runs/m1_s2_seed1.sh now reads test once with the last adapter after training.
result: resumed at 08:42 from step 1800 and stopped at step 1840 (state in runs/m1_s2_seed1/last is still step 1800).
decision: not worth 5.9 GPU-hours now. Seed 1 matched seed 0 at every val eval (400 to 1600, within about 1 point, p >= 0.12), and the margin over the best published number (11.7 to 15.6 points) is far beyond seed noise. Re-running the script finishes it and reads test if a reviewer asks for it. The GPU goes to the combined efficient model next, then RL.

## 2026-10-15 08:53  m2: combined efficient model
config: runs/m2_efficient.sh (S2 recipe, TIR image capped at 250,000 pixels, plain-number answers, 2 epochs; val every 400 steps in epoch 1 and every 800 in epoch 2; one test read with the last adapter).
result: smoke: loss 0.92 / 0.56 / 0.20, parse 100%, 6.7 s/step on the smoke mix.
decision: runs before RL because its code is ready and the RL code is not, so the GPU does not wait. Judged at steps 400 / 800 against S2 (78.15 / 80.07), the 250k-thermal run (76.67 / 78.64) and the plain-answer pilot (79.13 / 80.46); stopped there if clearly behind. Estimate about 8 h with the test read.
decision (2026-10-15 09:00): run to step 800 only (about 1.5 h, the time needed to write the RL code), then measure batch-1 latency with the step-800 adapter and stop; the run stays resumable. A full run and test read (about 8 h) add only a test number for the fast model, which the SOTA goal does not need.
result (2026-10-15 09:49): step 400: val Acc@0.5 74.51, parse 92.3% (FLIR 81.09 / M3FD 77.38 / MFAD 70.94, weak 70.70). The 156 unparsed answers (135 on RefMFAD) are four correct-looking numbers followed by a made-up new turn ("assistant <think> ..."): the model config's only eos is <|endoftext|>, so generate does not stop at <|im_end|>, and the plain-answer parser requires exactly four numbers. Scored on the first line: 77.85, parse 100%, weak 74.56 (S2 78.15, 250k thermal 76.67, plain pilot 79.13).
decision: an eval bug, not a model problem. eval.py now stops at <|im_end|> as well (also shortens evals: this one took 20 min instead of 12). JSON answers are unaffected (the parser finds "bbox_2d" first); the plain pilot happened to parse 100%. Step 800 is scored the same way from its saved answers, since the running process has the old code.

## 2026-10-15 09:52  phase 2: is there an aerial RGB-thermal grounding benchmark?
result: four web searches (RGB-T + UAV + referring expressions; DroneVehicle grounding; thermal/infrared referring in UAV MLLM benchmarks; FusionRS) found none. Aerial grounding benchmarks are RGB only: RefDrone (arXiv 2502.00392, 17,900 expressions), DVGBench (2601.00998), UniRef-UAV (2607.08267). Aerial RGB-T sets are detection or segmentation only: DroneVehicle (15,532 pairs), Kust4K (4,024 pairs, segmentation). FusionRS (2606.17020) pairs RGB with synthetic infrared-style images for retrieval and captioning, not grounding.
decision: no published aerial RGB-T grounding numbers to beat. Options for later: build referring expressions on DroneVehicle (a new benchmark, nothing to compare against), or run the S1 recipe on an RGB aerial benchmark with published numbers (RefDrone, DVGBench) for a drone SOTA claim without thermal. To decide with the user after RL.
result (2026-10-15 10:56): step 800 as logged by the running process (old eval code): Acc@0.5 15.40, parse 15.9%: the run-on answers got much more frequent. Scored on the first line: 79.68, Acc@0.7 68.06, weak 76.65, parse 100% (S2 at 800: 80.07; plain pilot 80.46; 250k thermal 78.64). Run stopped after this eval (state at step 800, resumable).
result (2026-10-15 11:07): runs/m2_efficient_latency.sh: step-800 adapter exported to FP8, TensorRT-LLM (stops at <|im_end|> itself): val Acc@0.5 80.02 (FLIR 79.77 / M3FD 80.36 / MFAD 80.10, weak 77.64, Acc@0.7 68.26, parse 100%). Batch-1 latency median 296 ms (first token 188 ms, 16 tokens at 7.1 ms), 4.75 samples/s batched. S2 under the same engine: 451 ms FP8 / 511 ms bf16, first token 271 / 283 ms.
decision: the three speed changes add up as estimated: -34% against S2 in FP8 and -42% against S2 in bf16, at S2's accuracy for the same step. The run stays at step 800; finishing it and reading test (about 6.5 h) only matters if the fast model needs its own test row. GPU goes to the RL pilot.

## 2026-10-15 11:13  m2: RL fine-tuning with an IoU reward, pilot
config: runs/m2_rl_iou.sh (thermoground/rl.py: from the final S2 adapter, same LoRA; per step 2 prompts x 8 answers sampled at temperature 1; reward = IoU with the true box, 0 if unparsed; advantage = reward minus the group mean over the group std; one on-policy update per batch, so no ratio, clipping or KL; lr 1e-5 after 10 warmup steps, AdamW, clip 1.0; dropout off; 300 steps = 600 prompts; val at 150 and 300).
result: smoke (64 prompts, 10 steps): 13 to 16 s/step, peak 22.6 GB, mean reward 0.65 / 0.95 at steps 5 / 10, no flat groups, answers 27 tokens, val (64) Acc@0.5 84.38, parse 100%.
decision: judged against S2's val at its last step with the same unmerged eval (84.65, Acc@0.7 74.90). Keep going only if Acc@0.7 or Acc@0.5 rises beyond noise by step 300; otherwise stop, RL does not pay on a converged SFT model here.
result (2026-10-15 12:07): step 150 (300 prompts, 2,400 sampled answers): val Acc@0.5 84.79, Acc@0.7 74.70, parse 100% (S2 merged eval 84.65 / 74.80); paired +31 / -28 at IoU 0.5 (p = 0.80), +41 / -43 at 0.7 (p = 0.91); mean val IoU 0.7475 vs 0.7469. Train reward per step 0.27 to 0.95 with no trend (2 prompts per step); no flat groups; 15 s/step, 22.7 GB.
decision: stopped at step 150 instead of 300: nothing moved, not even the mean IoU, so another 50 min would at best add a fraction of a point. With this budget (lr 1e-5, 2 x 8 samples per step) RL does not improve a converged SFT model on this benchmark. Not ruled out: a larger RL run (more prompts per step, hard-prompt filtering, higher lr). State at step 150 is resumable. GPU goes to the speed track.

## 2026-10-15 12:21  m2: one token per box coordinate, pilot
config: runs/m2_bins.sh (--answer bins: values 0..1000 are the last 1,001 ordinary vocabulary ids 247043..248043; their embedding rows, tied with the output layer, are trained through PEFT trainable_token_indices and start from their digits, 0.6 hundreds + 0.3 tens + 0.1 units; answers are 4 tokens + <|im_end|>, eval decodes 4 tokens; thermal capped at 250k; S2 recipe otherwise; pilot to step 800, val at 400 and 800).
result: smoke: from random rows, loss 10.7 / 5.1 / 2.3 and parse 78%; from the digit start, loss 5.9 / 3.0 / 1.7, parse 90.6%, Acc@0.5 1.6% at step 30 (plain answers: 60.9%), so the new tokens need far more steps than a smoke test. peft 0.21's disable_input_dtype_casting fails on TrainableTokensLayer (no cast_input_dtype_enabled); train.py sets the flag.
decision: speed track (c), changed from one-pass decoding to one token per coordinate: TensorRT-LLM would need context logits at four positions for one-pass decoding, while four coordinate tokens are plain generation in any engine: 4 decode steps instead of 16, about -85 ms. Judged at 400 / 800 against the efficient model (77.85 / 79.68); kept only within noise of it at 800.
result (2026-10-15 13:09): step 400: val Acc@0.5 70.28, Acc@0.7 57.53, parse 96.6% (FLIR 71.55 / M3FD 70.83 / MFAD 69.59, weak 67.95); the efficient model (plain answers) at 400: 77.85 / 65.65 / 100%. Train loss flat from step 240 (2.99) to 400 (2.95), about 3.7 nats per coordinate token against about 2.8 for the three digits of a plain-answer coordinate. Some answers are degenerate (x1 = x2).
decision: clearly behind (-7.6), stopped at step 400 (resumable). Plain cross-entropy over 1,001 unordered classes gives no credit for near misses; digits get that structure from pre-training. GPU goes to the speed track (a, b) measurement, which needs no training.

## 2026-10-15 13:33  m2: speed track (a, b) on the efficient model
config: runs/m2_speed.sh (step-800 efficient model, FP8, TensorRT-LLM; trtllm.py takes --mm-device cuda, which passes device="cuda" to the Qwen image processor through mm_processor_kwargs, and --reuse, which turns on KV block reuse with Gated DeltaNet state snapshots; it also times two questions on one train image).
result: CPU preprocessing measured alone on this VM: 80 to 95 ms per query (load 11 to 24 ms). In TensorRT-LLM: base 80.27 val Acc@0.5, first token 192 ms, total 302 ms, 4.9 samples/s; GPU preprocessing 80.17, first token 162 ms, total 265 ms, 8.0 samples/s. Reuse with a snapshot every 32 tokens: out of memory first (all 2,032 accuracy requests queued with their images on the GPU; now sent in chunks of 512), then 1.4 s per request: block reuse on a hybrid model forces chunked prefill at every snapshot point. Stopped.
decision: GPU preprocessing stays (-37 ms, +62% throughput, same accuracy). Reuse is retried with a single snapshot where the image part of the prompt ends, after the coordinate-token pilot.

## 2026-10-15 13:56  m2: coordinate tokens with Gaussian targets, pilot
config: runs/m2_bins_soft.sh (as runs/m2_bins.sh, plus --bin-sigma 2: coordinate tokens trained against a Gaussian over neighbouring values, sigma 2 of 1,000; pilot to step 400).
result: smoke: loss 6.24 / 4.08 / 3.08 (the floor is about 2.1 per coordinate with sigma 2), parse 65.6% at step 30 (one-hot: 90.6%). Below the 90% smoke bar, but loss falls and every parsed answer is coordinates; a new 1,001-token vocabulary needs more than 30 steps on 64 samples.
decision: launched anyway as the second and last variant of the design: judged at step 400 against the efficient model (77.85) and one-hot coordinate tokens (70.28). If clearly behind the efficient model, the design stops (two failed variants).
result (2026-10-15 14:46): step 400: val Acc@0.5 74.90, Acc@0.7 60.93, parse 99.7% (FLIR 75.99 / M3FD 73.21 / MFAD 74.60, weak 73.02). One-hot coordinate tokens at 400: 70.28; the efficient model (plain answers): 77.85, paired 81 vs 141 (p = 7e-5). Train loss 2.90 at 320, 2.89 at 400.
decision: Gaussian targets close more than half of the gap (+4.6), but the design is still clearly behind plain answers. Second failed variant, as the rule set before this run says: coordinate tokens stop here. Plain answers stay the answer format. Possible later (not now): a full-length run, since the new tokens may need more than 400 steps; label it a separate experiment with its own rule.
result (2026-10-15 14:57): image-prefix reuse with one snapshot where the image part ends (--snapshot-at 576 1024 1248): val Acc@0.5 79.97 (GPU preprocessing alone 80.17), 5.5 samples/s. Two questions on one train image: first 441 ms, second 239 ms; without reuse 301 / 262 ms. The batch-1 first-token/total numbers of this run are not valid (the full request reuses the cache of its own first-token request).
decision: reuse does not pay in TensorRT-LLM 1.3.0rc29 for this model: the first question gets 140 ms slower (prefill chunked at the snapshot points, snapshot copies), the second only 23 ms faster, because the vision encoder and preprocessing still run for every request and the 16 answer tokens (about 110 ms) stay. Dropped. Speed track result: efficient model + GPU preprocessing, 265 ms per query (S2: 511 ms bf16, 451 ms FP8). Next: finish the efficient model (resume from step 800, about 6.5 h with the test read), since its recipe is now the final fast model.

## 2026-10-15 14:59  m2: the efficient model, full run
config: runs/m2_efficient.sh resumed from step 800 (250k thermal, plain answers; val every 400 steps in epoch 1, every 800 in epoch 2; one test read with the last adapter, now with the eval that stops at <|im_end|>). Then FP8 export and TensorRT-LLM with GPU preprocessing.
decision: the speed track left this recipe as the fast model (265 ms per query at step 800, S2-level val for its step). Estimate about 5.5 h to the test result. Disk: the data volume has 17 GB free, under the 20 GB limit; training writes to the root disk (27 GB free), the FP8 export needs about 14 GB on the volume, so the rebuildable exports data/models/s2_plain (8.5 GB) and data/models/efficient (14 GB, step 800) have to go first; deleting outside data/tmp needs the user's OK.

## 2026-10-15 15:10  storage: merged exports removed
result: with the user's OK, deleted data/models/s2_plain (8.5 GB, bf16 export of the plain-answer pilot) and data/models/efficient (14 GB, bf16 + FP8 exports of the efficient model at step 800); data volume 17 -> 39 GB free. Their measurements are logged above (395 ms and 296 ms per query).
decision: merged exports are build outputs, not results: base model at the pinned revision + LoRA adapter + thermoground/export.py, rebuilt in about 5 minutes, e.g. `.venv/bin/python -m thermoground.export --adapter runs/m2_efficient/step-800 --out data/models/efficient --fp8`. The sources are the adapters: runs/<name>/step-*/, with second copies in data/backup_adapters/<name>/ (now including m2_efficient/step-800). Keep only the final models' exports (data/models/s2). Open risk: every copy is on this VM; an off-VM copy (private Hugging Face repo or the user's laptop) is still missing.
result (2026-10-15 20:44): finished at step 3324: val Acc@0.5 83.76, Acc@0.7 73.18 (S2 84.65 / 74.90). Test read once (HF, merged bf16, eval stopping at <|im_end|>), Acc@0.5 test / A / B / C: RefFLIR 86.60 / 96.42 / 83.44 / 75.41, RefM3FD 86.39 / 98.21 / 85.92 / 75.38, RefMFAD 82.96 / 94.30 / 81.24 / 74.65; Acc@0.7 71.25 / 78.60 / 75.61; parse 100%; 999 visual tokens per sample (S2 1,516). Paired against S2 on test: RefFLIR -1.90 (p = 0.001; testB -3.4, testC -3.7), RefM3FD -1.40 (p < 0.001; testB -3.1, testC -2.5), RefMFAD -0.26 (p = 0.50); testA equal everywhere. Still above the best published number in all 12 cells.
result (2026-10-15 20:53): runs/m2_efficient_final.sh: FP8 under TensorRT-LLM with GPU preprocessing: val Acc@0.5 83.81 (weak 81.39, Acc@0.7 72.93), batch-1 median 264 ms (first token 159 ms, 16 tokens at 7.1 ms), 7.9 samples/s.
decision: the fast model is the deployment row: 264 ms vs 511 ms for S2 (bf16, CPU preprocessing), -48%, 34% fewer visual tokens, at a measurable cost on RefFLIR and RefM3FD at night and on small objects (1.4 to 1.9 overall, about 3 on testB / testC) and none on RefMFAD. S2 stays the accuracy row. The two changes (250k thermal, plain answers) were not separated on test; the plain-answer pilot matched S2 at step 800 on val, so the cost most likely comes from the lower thermal resolution.

## 2026-10-17 19:29  phase 2 D0: benchmarks, data and licences (research)
result: RefDrone (arXiv 2502.00392, CVPR 2026 Findings): annotations on Hugging Face (sunzc-sunny/RefDrone, CC BY 4.0, not gated, 0.9 GB incl. the test set as base64 TSV); images are VisDrone2019-DET (mirror Voxel51/VisDrone2019-DET, 2.1 GB, 8,629 images; VisDrone itself is CC BY-NC-SA 3.0 per the mirrors, so research use only). 17,900 expressions, 11,362 with several targets and 847 with none (0 to 242 targets per expression). Metrics are instance-level Acc and F1 at IoU 0.5 plus image-level ones, no-target counted as true negative; best published NGDINO-B 44.08 / 62.59 / 68.20 / 57.22 (column names to confirm in the eval code). Code and NGDINO checkpoints released (MMDetection, torch 2.1). No later paper above NGDINO found.
result: DroneVehicle: official links are Baidu only (Google Drive "soon"); a full Hugging Face mirror McCheng/DroneVehicle (train / val / test zips, 14.0 GB, not gated, no licence stated). 28,439 RGB-infrared pairs at 840 x 712 with a 100 px white border, oriented boxes for five vehicle classes.
result: DroneCATS (arXiv 2609.01404, NAVER Cloud): MLLM alone in the control loop, AirSim with two Unreal environments, four actions as JSON, success = within 5 m and declaring finished; 20 episodes per task, flown twice. Success rates: Gemini 3.7 Flash 64.4 mean, Claude Opus 5 46.2, GPT-5 55.0, Qwen3.5-27B 39.4, Qwen3.5-9B 21.2, Qwen3.5-4B 6.2, Qwen3.5-2B 0; their fine-tuned Cosmos3-Edge-2B 31.2 in simulation and 55 on a real DJI Tello. Fine-tuned model released; benchmark and code "soon".
result: VTUAV (CVPR 2022): 500 RGB-thermal UAV sequences, 1.7M frame pairs at 1920 x 1080, Google Drive and Baidu; size and licence to check. Candidate for D3.
decision: D1 can start now: RefDrone + VisDrone images (3 GB) fit on the data volume (25 GB free). First reproduce NGDINO-T's published numbers with RefDrone's own evaluation (separate MMDetection environment), then our loader with several boxes and "no match". DroneVehicle (14 GB) and VTUAV wait for the extra 200 GB volume. D4-D6: DroneCATS uses AirSim, not Isaac Sim, and already measures our model family (Qwen3.5-4B: 6.2%), a clear target once its benchmark is released; the simulator choice waits for that release.
result (2026-10-17 20:10): downloads to data/vol2 (the new 200 GB volume): DroneVehicle mirror (14 GB), NGDINO checkpoints (13 GB); RefDrone annotations and VisDrone images in data/refdrone (2.9 GB), all 8,537 referenced images present. RefDrone profile: test 3,432 expressions on 1,595 images, 156 with no target, 1,148 with one, the rest with 2 to 51 (p99 18); train 13,022 (683 no target, max 242, p99 21); val 1,428 (only 7 no target). Images 960 x 540 to 2000 x 1500, mostly 1400 x 788 / 1050. Scoring (refdrone_metric.py): predictions with score >= 0.7 only; instance TP by greedy IoU >= 0.5 matching; no-target expressions are TN without predictions, FP with any; image-level TP only when the instance F1 of that expression is 1.0; instance and image Acc and F1.
decision (user): no reproduction of NGDINO; its scoring code is ported exactly into this repo instead and tested on hand-made cases. Drone grounding (D0 to D3) stays in this repo; the simulator and VLA (D4 to D6) get a new one.

## 2026-10-17 20:25  Phase 1 frozen; Phase 2 moves to a new repository
decision (user): the drone work continues in a new private repository, skygroundVLA; this repository stays as it is so its code can be studied, frozen at tag v1.0-phase1. Code needed there is copied, not imported. The RefDrone data moved with the new 200 GB volume to the new repository's data/.
