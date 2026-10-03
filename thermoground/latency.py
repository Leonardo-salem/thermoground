import argparse
import json
import os
import random
import statistics
import time

import torch
from peft import PeftModel
from transformers import AutoModelForImageTextToText

from thermoground import REVISIONS, data, prompts
from thermoground.eval import load_images, load_processor
from thermoground.fusion import attach_early_exit, image_span

WARMUP = 5


def timed(fn):
    torch.cuda.synchronize()
    start = time.perf_counter()
    out = fn()
    torch.cuda.synchronize()
    return out, time.perf_counter() - start


def summary(rows):
    out = {"n": len(rows)}
    for k in ("load", "preprocess", "vision", "prefill", "decode", "per_token", "total"):
        v = sorted(r[k] for r in rows)
        out[k] = {"median_ms": round(1000 * statistics.median(v), 1), "p90_ms": round(1000 * v[int(0.9 * (len(v) - 1))], 1)}
    out["new_tokens"] = statistics.median(r["new_tokens"] for r in rows)
    out["vis_tokens"] = statistics.median(r["vis_tokens"] for r in rows)
    return out


@torch.no_grad()
def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--adapter", help="LoRA adapter, merged before timing")
    p.add_argument("--modality", choices=["rgb", "tir", "rgbt"], default="rgb")
    p.add_argument("--early-exit", type=int, help="drop the TIR image tokens after this LLM layer")
    p.add_argument("--per-dataset", type=int, default=50, help="val samples per sub-dataset")
    p.add_argument("--answer", choices=["json", "plain"], default="json")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    model.eval()
    early_exit = attach_early_exit(model, args.early_exit) if args.early_exit is not None else None
    processor = load_processor(args.model, "left")
    recs = [r for ds in data.DATASETS for r in random.Random(0).sample(data.load(ds, "val"), args.per_dataset)]

    rows = []
    torch.cuda.reset_peak_memory_stats()
    for i, r in enumerate(recs[:WARMUP] + recs):
        start = time.perf_counter()
        images = load_images(r, args.modality)
        t_load = time.perf_counter() - start

        def prepare():
            text = processor.apply_chat_template(
                prompts.messages(r["expr"], len(images), answer=args.answer), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            return processor(text=[text], images=images, return_tensors="pt").to("cuda")

        inputs, t_pre = timed(prepare)
        if early_exit is not None:
            early_exit.drop = image_span(inputs["input_ids"], model.config, 1)
        _, t_vis = timed(lambda: model.model.get_image_features(inputs["pixel_values"], inputs["image_grid_thw"]))
        _, t_fwd = timed(lambda: model(**inputs, logits_to_keep=1))  # vision + prefill, first token's logits
        out, t_gen = timed(lambda: model.generate(**inputs, max_new_tokens=64, do_sample=False))
        new = out.shape[1] - inputs["input_ids"].shape[1]
        if i < WARMUP:
            continue
        rows.append({
            "dataset": r["dataset"],
            "load": t_load,
            "preprocess": t_pre,
            "vision": t_vis,
            "prefill": t_fwd - t_vis,
            "decode": t_gen - t_fwd,
            "per_token": (t_gen - t_fwd) / max(new - 1, 1),
            "total": t_load + t_pre + t_gen,
            "new_tokens": new,
            "vis_tokens": int(inputs["image_grid_thw"].prod(-1).sum()) // 4,
        })
    result = {
        "model": args.model,
        "adapter": args.adapter,
        "modality": args.modality,
        "early_exit": args.early_exit,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        "all": summary(rows),
        **{ds: summary([r for r in rows if r["dataset"] == ds]) for ds in data.DATASETS},
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "latency.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({k: v["median_ms"] for k, v in result["all"].items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
