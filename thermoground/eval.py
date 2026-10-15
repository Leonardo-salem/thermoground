import argparse
import json
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

import torch
from peft import PeftModel
from PIL import Image
from safetensors import safe_open
from transformers import AutoModelForImageTextToText, AutoProcessor

from thermoground import REVISIONS, data, prompts
from thermoground.fusion import Fusion, attach, attach_early_exit, image_span


def iou(a, b):
    iw = min(a[2], b[2]) - max(a[0], b[0])
    ih = min(a[3], b[3]) - max(a[1], b[1])
    if iw <= 0 or ih <= 0:
        return 0.0
    inter = iw * ih
    return inter / ((a[2] - a[0]) * (a[3] - a[1]) + (b[2] - b[0]) * (b[3] - b[1]) - inter)


def summarize(rows):
    n = len(rows)
    if n == 0:
        return {"n": 0}
    return {
        "n": n,
        "acc50": round(100 * sum(r["iou"] >= 0.5 for r in rows) / n, 2),
        "acc70": round(100 * sum(r["iou"] >= 0.7 for r in rows) / n, 2),
        "parse": round(100 * sum(r["pred"] is not None for r in rows) / n, 2),
    }


def metrics(rows):
    out = {}
    for ds in data.DATASETS + ("all",):
        sel = [r for r in rows if ds in ("all", r["dataset"])]
        out[ds] = {
            "all": summarize(sel),
            "weak": summarize([r for r in sel if r["light"] in data.WEAK]),
            "normal": summarize([r for r in sel if r["light"] not in data.WEAK]),
        }
        if sel and sel[0]["split"] == "test":
            # the paper's overall number is test.pth; testA/testB hold 18 instances it lacks
            for name in ("test", "testA", "testB", "testC"):
                out[ds][name] = summarize([r for r in sel if name in r["subsets"]])
    return out


def load_processor(model_name, padding_side, max_pixels=prompts.MAX_PIXELS):
    processor = AutoProcessor.from_pretrained(
        model_name, revision=REVISIONS.get(model_name), min_pixels=prompts.MIN_PIXELS, max_pixels=max_pixels
    )
    processor.tokenizer.padding_side = padding_side
    assert processor.image_processor.size.longest_edge == max_pixels
    return processor


def load_images(rec, modality, tir_max_pixels=None):
    if modality == "tir":
        return [Image.open(rec["tir"]).convert("RGB")]
    rgb = Image.open(rec["rgb"]).convert("RGB")
    if modality == "rgb":
        return [rgb]
    if modality == "rgbrgb":  # control: the S2 input with the thermal image replaced by a copy of the RGB image
        return [rgb, rgb.copy()]
    tir = Image.open(rec["tir"]).convert("RGB")
    w, h = tir.size
    if tir_max_pixels and w * h > tir_max_pixels:
        s = (tir_max_pixels / (w * h)) ** 0.5
        tir = tir.resize((round(w * s), round(h * s)), Image.BICUBIC)
    return [tir, rgb] if modality == "trgb" else [rgb, tir]


def size_batches(recs, batch_size):
    """Consecutive records of the same image size, so every row drops the same number of tokens."""
    out = []
    for r in recs:
        size = Image.open(r["rgb"]).size
        if out and out[-1][0] == size and len(out[-1][1]) < batch_size:
            out[-1][1].append(r)
        else:
            out.append((size, [r]))
    return [b for _, b in out]


def tir_inputs(processor, images):
    """TIR images for the fusion module; same preprocessing as RGB, never shown to the LLM as tokens."""
    t = processor.image_processor(images=images, return_tensors="pt")
    return t["pixel_values"], t["image_grid_thw"]


def end_ids(processor):
    return processor.tokenizer.convert_tokens_to_ids(["<|im_end|>", "<|endoftext|>"])


@torch.no_grad()
def predict(
    model, processor, recs, modality, batch_size, max_new_tokens=128, fusion=None, early_exit=None, tir_max_pixels=None,
    answer="json",
):
    rows = []
    pool = ThreadPoolExecutor(8)
    if early_exit is not None:
        batches = size_batches(recs, batch_size)
    else:
        batches = [recs[i : i + batch_size] for i in range(0, len(recs), batch_size)]
    for batch in batches:
        images = list(pool.map(lambda r: load_images(r, modality, tir_max_pixels), batch))
        llm_images = [ims[:1] for ims in images] if modality == "fused" else images
        texts = [
            processor.apply_chat_template(
                prompts.messages(r["expr"], len(ims), modality == "trgb", answer),
                tokenize=False,
                add_generation_prompt=True,
                enable_thinking=False,
            )
            for r, ims in zip(batch, llm_images)
        ]
        inputs = processor(
            text=texts, images=[im for ims in llm_images for im in ims], padding=True, return_tensors="pt"
        ).to(model.device)
        if modality == "fused":
            fusion.tir = tir_inputs(processor, [ims[1] for ims in images])
        if early_exit is not None:
            early_exit.drop = image_span(inputs["input_ids"], model.config, 0 if modality == "trgb" else 1)
        # The config's only eos is <|endoftext|>; without <|im_end|> a model may run on into a new turn, which
        # breaks the strict plain-answer parse (7.7% of val answers at step 400 of runs/m2_efficient).
        out = model.generate(
            **inputs, max_new_tokens=4 if answer == "bins" else max_new_tokens, do_sample=False,
            eos_token_id=end_ids(processor), pad_token_id=processor.tokenizer.pad_token_id,
        )
        new = out[:, inputs["input_ids"].shape[1] :]
        answers = processor.batch_decode(new, skip_special_tokens=True)
        vis_tokens = (inputs["image_grid_thw"].prod(-1) // 4).view(len(batch), -1).sum(-1).tolist()
        for r, ims, text, ids, n in zip(batch, images, answers, new.tolist(), vis_tokens):
            w, h = ims[0].size
            box = prompts.box_from_ids(ids) if answer == "bins" else prompts.parse_box(text)
            if answer == "bins":
                text = " ".join(str(i - prompts.BIN0) for i in ids)
            pred = prompts.from_model(box, w, h) if box else None
            rows.append({**r, "raw": text, "pred": pred, "iou": iou(pred, r["box"]) if pred else 0.0, "vis_tokens": n})
    return rows


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--modality", choices=["rgb", "tir", "rgbt", "rgbrgb", "trgb", "fused"], default="rgb")
    p.add_argument("--early-exit", type=int, help="drop the TIR image tokens after this LLM layer")
    p.add_argument("--adapter", help="LoRA adapter directory saved by train.py")
    p.add_argument("--fusion", help="fusion.safetensors saved by train.py, for --modality fused")
    p.add_argument("--out", required=True)
    p.add_argument("--split", choices=["val", "test"], default="val", help="test only for the final models, once (S4)")
    p.add_argument("--limit", type=int, default=0, help="random subset, for smoke tests")
    p.add_argument("--datasets", nargs="+", choices=data.DATASETS, default=list(data.DATASETS))
    p.add_argument("--batch-size", type=int, default=16)
    p.add_argument("--max-pixels", type=int, default=prompts.MAX_PIXELS, help="pixel cap for every image")
    p.add_argument("--tir-max-pixels", type=int, help="lower pixel cap for the TIR image only")
    p.add_argument("--answer", choices=["json", "plain", "bins"], default="json", help="answer format the model was trained on")
    args = p.parse_args()

    recs = [r for ds in args.datasets for r in data.load(ds, args.split)]
    if args.limit:
        recs = random.Random(0).sample(recs, args.limit)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), dtype=torch.bfloat16, device_map="cuda"
    )
    if args.adapter:
        # merged into the bf16 weights, as it would be deployed; unmerged LoRA runs a slow fp32 path
        model = PeftModel.from_pretrained(model, args.adapter).merge_and_unload()
    fusion = None
    if args.modality == "fused":
        with safe_open(args.fusion, "pt") as f:
            keys = list(f.keys())
        mode = "mlp" if any(k.startswith("mlp.") for k in keys) else "add"
        fusion = Fusion(model.model.visual, norm=any(k.startswith("norm.") for k in keys), mode=mode)
        fusion.load(args.fusion)
        fusion.merge()
        attach(model, fusion)
    early_exit = attach_early_exit(model, args.early_exit) if args.early_exit is not None else None
    model.eval()
    processor = load_processor(args.model, "left", args.max_pixels)

    torch.cuda.reset_peak_memory_stats()
    start = time.time()
    rows = predict(
        model, processor, recs, args.modality, args.batch_size, fusion=fusion, early_exit=early_exit,
        tir_max_pixels=args.tir_max_pixels, answer=args.answer,
    )
    # Zero-shot models sometimes reason in prose before the box; let only those run long.
    retry = [i for i, r in enumerate(rows) if r["pred"] is None]
    if retry:
        again = predict(
            model, processor, [recs[i] for i in retry], args.modality, args.batch_size, 1024, fusion, early_exit,
            args.tir_max_pixels, args.answer,
        )
        for i, r in zip(retry, again):
            rows[i] = r
    elapsed = time.time() - start

    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "predictions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = {
        "model": args.model,
        "adapter": args.adapter,
        "fusion": args.fusion,
        "early_exit": args.early_exit,
        "modality": args.modality,
        "split": args.split,
        "max_pixels": args.max_pixels,
        "tir_max_pixels": args.tir_max_pixels,
        "answer": args.answer,
        "samples_per_s": round(len(rows) / elapsed, 2),
        "vis_tokens": round(sum(r["vis_tokens"] for r in rows) / len(rows), 1),
        "batch_size": args.batch_size,
        "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
        **metrics(rows),
    }
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(m, f, indent=1)
    print(json.dumps({k: v["all"] for k, v in m.items() if isinstance(v, dict)}))


if __name__ == "__main__":
    main()
