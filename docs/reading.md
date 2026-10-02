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

## Fusion (thermoground/fusion.py)
The vision tower turns each 32x32 image area into one 2560-d token in the LLM's embedding space. S3 runs the TIR image through a copy of that tower with its own LoRA, then edits each RGB token with a correction computed from the RGB and TIR tokens at the same grid position: z = v_rgb + g * mlp([v_rgb ; v_tir]). g starts at zero, so training begins exactly at the S1 rgb model and only opens the thermal path where it lowers the loss; the LLM sees as many tokens as with RGB alone. The wrapper replaces Qwen3_5Model.get_image_features, the function that produces the tokens scattered into the image placeholders.
- Qwen3.5 image path: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py (get_image_features, forward)
- Zero-initialised gating of a new input into a pretrained model: Flamingo https://arxiv.org/abs/2204.14198, ControlNet https://arxiv.org/abs/2302.05543
- Asymmetric RGB/TIR LoRA ranks: RGBT-GroundBench https://arxiv.org/abs/2512.24561
With --fusion-mode add the mlp is dropped and z = v_rgb + g * v_tir: the gate's gradient is then the thermal token itself, which the LLM already reads. This is the variant that learned; it still ended at RGB-only accuracy.

## Early exit (thermoground/fusion.py, attach_early_exit)
Two images go to the LLM, but one image's tokens (vision_start, pads, vision_end) are removed from the hidden states after layer k; every other token keeps its original rotary position, so the RGB and text tokens see the same positions as in the full sequence. With the thermal image first, RGB and text tokens can absorb it through attention and the Gated DeltaNet state in layers 0..k-1, and the remaining 32-k layers run on the RGB-only length. The replacement forward builds separate masks for the full-length layers (< k) and the shortened ones; in cached decoding the layers keep KV caches of different lengths, so k must be past layer 3, the first attention layer, whose cache generate() uses as the sequence length.
- FastV, dropping image tokens after layer 2: https://arxiv.org/abs/2403.06764
- PyramidDrop, dropping tokens in stages: https://arxiv.org/abs/2410.17247
- The text model forward it replaces: https://github.com/huggingface/transformers/blob/main/src/transformers/models/qwen3_5/modeling_qwen3_5.py (Qwen3_5TextModel.forward)

