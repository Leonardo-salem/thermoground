import argparse
import os

import torch
from peft import PeftModel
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


if __name__ == "__main__":
    main()
