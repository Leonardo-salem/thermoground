# Reading

## Loader (thermoground/data.py)
The benchmark ships one torch-pickled list per split and per condition (illumination, size, occlusion, scene, weather). Each entry is an image file name shared by the rgb/ and ir/ folders, the image size, an x, y, w, h box, the expression, and integer condition codes. The loader turns entries into dicts with x1, y1, x2, y2 boxes and a light label; test instances also record which of the test/testA/testB/testC files contain them.
- RGBT-GroundBench paper, Sec. 3.3: https://arxiv.org/abs/2512.24561
- Reference loader: https://github.com/crazyxiaoxi/RGBT-GroundBench/blob/main/datasets/data_loader.py (TransVGDataset.pull_item)

## Eval (thermoground/eval.py)
Batched greedy generation with left padding (decoder-only models continue from the right end of each row). The Qwen processor resizes each image to multiples of 32 within a pixel budget and turns every 32x32 area into one LLM token; the model answers boxes as 0..1000 of the image size, which are scaled back to original pixels before IoU. Acc@0.5 counts IoU >= 0.5, as in the benchmark's eval_utils.
- Benchmark metric code: https://github.com/crazyxiaoxi/RGBT-GroundBench/blob/main/utils/eval_utils.py
- Qwen image resizing (smart_resize): https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen2_vl/image_processing_qwen2_vl.py
- Qwen3-VL grounding and relative coordinates: https://github.com/QwenLM/Qwen3-VL

## LoRA training (thermoground/train.py)
LoRA freezes the base weights W and learns a low-rank update W + (alpha/r) * B A on selected linear layers, with B initialised to zero so training starts from the base model. Here it covers every linear layer of the LLM blocks, including the Gated DeltaNet projections; the vision tower and merger stay frozen. The loss is next-token cross-entropy on the answer tokens only; the prompt, image tokens and padding are masked with -100.
- LoRA paper: https://arxiv.org/abs/2106.09685
- PEFT LoRA layers and dtype handling: https://github.com/huggingface/peft/blob/main/src/peft/tuners/lora/layer.py
- "LoRA Without Regret" (lr, rank, which layers): https://thinkingmachines.ai/blog/lora/
