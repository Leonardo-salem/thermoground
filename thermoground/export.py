import argparse
import json
import os
import shutil

import torch
from huggingface_hub import hf_hub_download
from peft import PeftModel
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, FineGrainedFP8Config

from thermoground import REVISIONS
from thermoground.eval import load_processor


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", required=True, help="LoRA adapter directory saved by train.py")
    p.add_argument("--out", required=True, help="writes <out>/bf16 (merged) and, with --fp8, <out>/fp8")
    p.add_argument("--fp8", action="store_true", help="LLM linear weights in FP8 e4m3 with 128x128 block scales")
    args = p.parse_args()

    bf16 = os.path.join(args.out, "bf16")
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), dtype=torch.bfloat16, device_map="cuda"
    )
    model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.save_pretrained(bf16)
    load_processor(args.model, "left").save_pretrained(bf16)
    if args.model in REVISIONS:
        # transformers 5.17 rewrites the config (vision rope_type "axial", partial_rotary_factor moved), which
        # TensorRT-LLM 1.3 rejects; the weights are unchanged, so ship the original config.
        original = hf_hub_download(args.model, "config.json", revision=REVISIONS[args.model])
        shutil.copy(original, os.path.join(bf16, "config.json"))
    del model
    torch.cuda.empty_cache()
    if args.fp8:
        # Kept in bf16 as in Qwen's own FP8 releases: the vision tower, lm_head, and the Gated DeltaNet
        # in_proj_a / in_proj_b, whose 32 outputs set the decay and write strength of the recurrent state;
        # in FP8 their error compounds over the sequence (val parse rate fell to 59% on a 32-sample check).
        keep = ["model.visual", "lm_head", "in_proj_a", "in_proj_b"]
        config = FineGrainedFP8Config(modules_to_not_convert=keep)
        model = AutoModelForImageTextToText.from_pretrained(bf16, quantization_config=config, device_map="cuda")
        fp8 = os.path.join(args.out, "fp8")
        model.save_pretrained(fp8)
        load_processor(args.model, "left").save_pretrained(fp8)
        if args.model in REVISIONS:
            # As for bf16, ship the original config, plus the quantization block with every unquantized linear
            # layer named in full, the form of Qwen's FP8 releases that TensorRT-LLM reads.
            with open(os.path.join(fp8, "config.json")) as f:
                quant = json.load(f)["quantization_config"]
            with safe_open(os.path.join(fp8, "model.safetensors"), "pt") as f:
                quantized = {n[: -len(".weight_scale_inv")] for n in f.keys() if n.endswith(".weight_scale_inv")}
                kept = {
                    n[: -len(".weight")] for n in f.keys() if n.endswith(".weight") and len(f.get_slice(n).get_shape()) >= 2
                }
            quant["modules_to_not_convert"] = sorted(kept - quantized)
            with open(hf_hub_download(args.model, "config.json", revision=REVISIONS[args.model])) as f:
                config = json.load(f)
            config["quantization_config"] = quant
            with open(os.path.join(fp8, "config.json"), "w") as f:
                json.dump(config, f, indent=2)


if __name__ == "__main__":
    main()
