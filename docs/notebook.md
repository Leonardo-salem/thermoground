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
