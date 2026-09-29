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
