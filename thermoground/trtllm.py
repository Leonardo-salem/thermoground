import argparse
import json
import os
import random
import statistics
import time

from tensorrt_llm import LLM, SamplingParams
from tensorrt_llm.llmapi import CudaGraphConfig, KvCacheConfig

from thermoground import data, prompts
from thermoground.eval import iou, load_images, load_processor, metrics

WARMUP = 5


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", required=True, help="merged checkpoint directory written by thermoground.export")
    p.add_argument("--modality", choices=["rgb", "tir", "rgbt"], default="rgbt")
    p.add_argument("--max-batch-size", type=int, default=16)
    p.add_argument("--latency-per-dataset", type=int, default=50, help="val samples per sub-dataset timed one at a time")
    p.add_argument("--answer", choices=["json", "plain"], default="json")
    p.add_argument("--tir-max-pixels", type=int, help="lower pixel cap for the TIR image only")
    p.add_argument("--out", required=True)
    args = p.parse_args()

    llm = LLM(
        model=args.model,
        max_batch_size=args.max_batch_size,
        cuda_graph_config=CudaGraphConfig(max_batch_size=args.max_batch_size, enable_padding=True),
        kv_cache_config=KvCacheConfig(free_gpu_memory_fraction=0.4),
    )
    processor = load_processor(args.model, "left")  # chat template only; the engine runs its own copy on the images
    greedy = SamplingParams(max_tokens=128, temperature=0.0)
    first = SamplingParams(max_tokens=1, temperature=0.0)

    def request(r):
        images = load_images(r, args.modality, args.tir_max_pixels)
        text = processor.apply_chat_template(
            prompts.messages(r["expr"], len(images), answer=args.answer), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        return {"prompt": text, "multi_modal_data": {"image": images}}, images[0].size

    # Accuracy and throughput: every val request at once, batched by the engine.
    val = [r for ds in data.DATASETS for r in data.load(ds, "val")]
    start = time.time()
    reqs = [request(r) for r in val]
    outs = llm.generate([q for q, _ in reqs], greedy)
    elapsed = time.time() - start
    rows = []
    for r, (_, (w, h)), o in zip(val, reqs, outs):
        text = o.outputs[0].text
        box = prompts.parse_box(text)
        pred = prompts.from_model(box, w, h) if box else None
        rows.append({**r, "raw": text, "pred": pred, "iou": iou(pred, r["box"]) if pred else 0.0})

    # Batch-1 latency, end to end from the image files: first token, then the full answer.
    sample = [r for ds in data.DATASETS for r in random.Random(0).sample(data.load(ds, "val"), args.latency_per_dataset)]
    lat = []
    for i, r in enumerate(sample[:WARMUP] + sample):
        t0 = time.perf_counter()
        llm.generate([request(r)[0]], first)
        t_first = time.perf_counter() - t0
        t0 = time.perf_counter()
        o = llm.generate([request(r)[0]], greedy)[0]
        t_full = time.perf_counter() - t0
        n = len(o.outputs[0].token_ids)
        if i >= WARMUP:
            lat.append({"dataset": r["dataset"], "first": t_first, "total": t_full, "per_token": (t_full - t_first) / max(n - 1, 1), "tokens": n})

    def med(key, rs):
        return round(1000 * statistics.median(x[key] for x in rs), 1)

    result = {
        "model": args.model,
        "modality": args.modality,
        "tir_max_pixels": args.tir_max_pixels,
        "answer": args.answer,
        "engine": "tensorrt_llm pytorch backend, cuda graphs",
        "samples_per_s": round(len(rows) / elapsed, 2),
        "latency_ms": {
            ds: {"first_token": med("first", rs), "total": med("total", rs), "per_token": med("per_token", rs), "tokens": statistics.median(x["tokens"] for x in rs)}
            for ds, rs in [("all", lat)] + [(d, [x for x in lat if x["dataset"] == d]) for d in data.DATASETS]
        },
        **metrics(rows),
    }
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "predictions.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    with open(os.path.join(args.out, "metrics.json"), "w") as f:
        json.dump(result, f, indent=1)
    print(json.dumps({"acc50": result["all"]["all"]["acc50"], "samples_per_s": result["samples_per_s"], "latency": result["latency_ms"]["all"]}))


if __name__ == "__main__":
    main()
