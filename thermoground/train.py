import argparse
import json
import math
import os
import random
import shutil
import time
from functools import partial

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import LoraConfig, PeftModel, get_peft_model, set_peft_model_state_dict
from peft.helpers import disable_input_dtype_casting
from peft.tuners.trainable_tokens.layer import TrainableTokensLayer
from peft.tuners.tuners_utils import BaseTunerLayer
from safetensors.torch import load_file
from torch.utils.data import DataLoader
from transformers import AutoModelForImageTextToText, get_cosine_schedule_with_warmup, set_seed

from thermoground import REVISIONS, data, prompts
from thermoground.eval import load_images, load_processor, metrics, predict, tir_inputs
from thermoground.fusion import Fusion, attach, attach_early_exit, image_span

# Every linear projection in the LLM blocks: Gated DeltaNet, full attention and MLP. Vision tower untouched.
LLM_LINEARS = (
    r".*language_model\.layers\.\d+\.("
    r"linear_attn\.(in_proj_qkv|in_proj_z|in_proj_a|in_proj_b|out_proj)"
    r"|self_attn\.(q_proj|k_proj|v_proj|o_proj)"
    r"|mlp\.(gate_proj|up_proj|down_proj))"
)


# Thermal pixel budgets for --modality rgbt_budget: 0 drops the thermal image (RGB-only prompt), None is the full S2
# input (the processor's own 1 MP cap).
TIR_BUDGETS = (0, 65_536, 250_000, None)


def budget_images(rec):
    """S2 input with a thermal budget drawn per sample (DataLoader workers seed `random` from torch)."""
    cap = random.choice(TIR_BUDGETS)
    return load_images(rec, "rgb") if cap == 0 else load_images(rec, "rgbt", cap)


def collate(batch, processor, modality, tir_max_pixels=None, answer_format="json"):
    texts, images, tirs, answers = [], [], [], []
    for r in batch:
        ims = budget_images(r) if modality == "rgbt_budget" else load_images(r, modality, tir_max_pixels)
        if modality == "fused":
            ims, tir = ims[:1], ims[1]
            tirs.append(tir)
        w, h = ims[0].size
        prompt = processor.apply_chat_template(
            prompts.messages(r["expr"], len(ims), modality == "trgb", answer_format),
            tokenize=False,
            add_generation_prompt=True,
            enable_thinking=False,
        )
        if answer_format == "bins":
            texts.append(prompt)
            answers.append(prompts.answer_ids(r["box"], w, h) + [processor.tokenizer.convert_tokens_to_ids("<|im_end|>")])
        else:
            answer = prompts.answer_text(r["box"], w, h, answer_format) + "<|im_end|>"
            texts.append(prompt + answer)
            answers.append(processor.tokenizer(answer, add_special_tokens=False)["input_ids"])
        images += ims
    inputs = processor(text=texts, images=images, padding=True, return_tensors="pt")
    if tirs:
        inputs["tir_pixel_values"], inputs["tir_grid_thw"] = tir_inputs(processor, tirs)
    if answer_format == "bins":
        # Coordinate ids could merge with their neighbours if written as text, so they are appended as ids; all
        # answers have the same length, so left padding still ends every row with its answer.
        ids = torch.tensor(answers)
        inputs["input_ids"] = torch.cat([inputs["input_ids"], ids], 1)
        inputs["attention_mask"] = torch.cat([inputs["attention_mask"], torch.ones_like(ids)], 1)
        inputs["mm_token_type_ids"] = torch.cat([inputs["mm_token_type_ids"], torch.zeros_like(ids)], 1)
    # Left padding puts every answer at the end of its row, so logits are only needed for the last
    # few positions (see answer_loss); loss only on the answer tokens.
    labels = torch.full_like(inputs["input_ids"], -100)
    for i, ids in enumerate(answers):
        assert inputs["input_ids"][i, -len(ids) :].tolist() == ids, "answer tokens differ inside the prompt"
        labels[i, -len(ids) :] = torch.tensor(ids)
    inputs["labels"] = labels
    return inputs


@torch.no_grad()
def init_coordinate_tokens(model, tokenizer):
    """Start each coordinate token from its digits (0.6 hundreds + 0.3 tens + 0.1 units), so that nearby values start
    close; the rows are tied to the output layer, so this also seeds the logits. From random CJK rows the smoke test
    parsed 78%."""
    layer = next(m for m in model.modules() if isinstance(m, TrainableTokensLayer) and m.tied_adapter is None)
    emb = layer.base_layer.weight
    digit = [tokenizer.convert_tokens_to_ids(str(d)) for d in range(10)]
    rows = []
    for v in range(prompts.N_BINS):
        h, t, u = (int(c) for c in f"{min(v, 999):03d}")
        row = 0.6 * emb[digit[h]].float() + 0.3 * emb[digit[t]].float() + 0.1 * emb[digit[u]].float()
        rows.append(row * emb[digit[h]].float().norm() / row.norm())
    delta = layer.trainable_tokens_delta["default"]
    delta.copy_(torch.stack(rows).to(delta.dtype))


def answer_loss(model, batch, bin_sigma=0.0):
    labels = batch.pop("labels")
    k = int((labels != -100).sum(1).max())
    logits = model(**batch, logits_to_keep=k + 1).logits[:, :-1].float()
    labels = labels[:, -k:]
    if not bin_sigma:
        return torch.nn.functional.cross_entropy(logits.flatten(0, 1), labels.flatten(), ignore_index=-100)
    # Coordinate tokens: a Gaussian target over neighbouring values, so a near miss costs less than a far one.
    logp = torch.log_softmax(logits, -1)
    hard = -logp.gather(-1, labels.clamp(min=0)[..., None]).squeeze(-1)
    value = (labels - prompts.BIN0).clamp(0, prompts.N_BINS - 1).float()
    grid = torch.arange(prompts.N_BINS, device=logits.device, dtype=torch.float32)
    target = torch.softmax(-((grid - value[..., None]) ** 2) / (2 * bin_sigma**2), -1)
    soft = -(target * logp[..., prompts.BIN0 : prompts.BIN0 + prompts.N_BINS]).sum(-1)
    is_bin = (labels >= prompts.BIN0) & (labels < prompts.BIN0 + prompts.N_BINS)
    mask = labels != -100
    return (torch.where(is_bin, soft, hard) * mask).sum() / mask.sum()


def grouped_batches(recs, batch_size, rng):
    """Micro-batches drawn from one sub-dataset each (same image size, little padding), in random order."""
    batches = []
    for ds in data.DATASETS:
        idx = [i for i, r in enumerate(recs) if r["dataset"] == ds]
        rng.shuffle(idx)
        batches += [idx[i : i + batch_size] for i in range(0, len(idx) - batch_size + 1, batch_size)]
    rng.shuffle(batches)
    return batches


def evaluate(
    model, fusion, processor, val, modality, out, step, epoch, early_exit=None, tir_max_pixels=None, answer="json"
):
    model.eval()
    start = time.time()
    with torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model), disable_input_dtype_casting(fusion, active=fusion is not None):
        rows = predict(
            model, processor, val, modality, 16, fusion=fusion, early_exit=early_exit, tir_max_pixels=tir_max_pixels,
            answer=answer,
        )
    model.train()
    with open(os.path.join(out, f"val-step{step}.jsonl"), "w") as f:
        for r in rows:
            f.write(json.dumps(r) + "\n")
    m = metrics(rows)
    log(out, {"step": step, "epoch": round(epoch, 3), "eval_s": round(time.time() - start), "val": m})
    return m["all"]["all"]["acc50"]


def save_state(out, model, fusion, opt, sched, step, micro, epoch_idx, pos):
    """Everything needed to continue the run: weights, optimizer, schedule, RNG and data position."""
    tmp, last = os.path.join(out, "last.tmp"), os.path.join(out, "last")
    shutil.rmtree(tmp, ignore_errors=True)
    model.save_pretrained(tmp)
    if fusion is not None:
        fusion.save(os.path.join(tmp, "fusion.safetensors"))
    state = {"step": step, "micro": micro, "epoch_idx": epoch_idx, "pos": pos, "opt": opt.state_dict()}
    state |= {"sched": sched.state_dict(), "cpu_rng": torch.get_rng_state(), "cuda_rng": torch.cuda.get_rng_state_all()}
    torch.save(state, os.path.join(tmp, "state.pt"))
    shutil.rmtree(last, ignore_errors=True)
    os.rename(tmp, last)


def logged_val_steps(out):
    path = os.path.join(out, "metrics.jsonl")
    if not os.path.exists(path):
        return set()
    return {e["step"] for e in map(json.loads, open(path)) if "val" in e}


def log(out, entry):
    print(json.dumps(entry if "val" not in entry else {**entry, "val": entry["val"]["all"]["all"]}), flush=True)
    with open(os.path.join(out, "metrics.jsonl"), "a") as f:
        f.write(json.dumps(entry) + "\n")


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument(
        "--modality", choices=["rgb", "tir", "rgbt", "rgbrgb", "trgb", "fused", "rgbt_budget"], default="rgb"
    )
    p.add_argument("--early-exit", type=int, help="drop the TIR image tokens after this LLM layer")
    p.add_argument("--tir-max-pixels", type=int, help="lower pixel cap for the TIR image, in training and eval")
    p.add_argument("--max-pixels", type=int, default=prompts.MAX_PIXELS, help="pixel cap for every image")
    p.add_argument("--datasets", nargs="+", choices=data.DATASETS, default=list(data.DATASETS),
                   help="sub-datasets to train and validate on (the benchmark trains one model per sub-dataset)")
    p.add_argument("--answer", choices=["json", "plain", "bins"], default="json",
                   help="plain: four numbers, 17 tokens; bins: one token per coordinate, 5 tokens")
    p.add_argument("--bin-sigma", type=float, default=0.0, help="bins: Gaussian target width in coordinate steps; 0 = one-hot")
    p.add_argument("--init-adapter", help="start the LLM LoRA from this adapter (S3 starts from S1 rgb)")
    p.add_argument("--out", required=True)
    p.add_argument("--epochs", type=int, default=2)
    p.add_argument("--lr", type=float, default=1e-4)
    p.add_argument("--fusion-lr", type=float, help="lr of the fusion module (TIR LoRA, mlp, g); default --lr")
    p.add_argument("--fusion-eps", type=float, default=1e-8, help="AdamW eps of the fusion module")
    p.add_argument("--gate-lr", type=float, help="lr of the fusion gate g; default --fusion-lr")
    p.add_argument("--fusion-zero", choices=["gate", "out"], default="gate", help="what starts at zero in the fusion")
    p.add_argument("--fusion-norm", action="store_true", help="LayerNorm on the fusion mlp input")
    p.add_argument("--fusion-mode", choices=["mlp", "add"], default="mlp", help="add: z = v_rgb + g * v_tir")
    p.add_argument("--warmup", type=float, default=0.03)
    p.add_argument("--batch-size", type=int, default=4)
    p.add_argument("--grad-accum", type=int, default=4)
    p.add_argument("--lora-r", type=int, default=16)
    p.add_argument("--lora-alpha", type=int, default=32)
    p.add_argument("--lora-dropout", type=float, default=0.05)
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--no-grad-ckpt", action="store_true", help="faster when memory allows (batch 2 fits on 48 GB)")
    p.add_argument("--save-every", type=int, default=200)
    p.add_argument("--eval-every", type=int, default=200, help="val eval interval in epoch 1")
    p.add_argument("--eval-every-late", type=int, default=400, help="val eval interval after epoch 1")
    p.add_argument("--max-steps", type=int, default=0, help="stop early; the lr schedule still spans all epochs")
    p.add_argument("--limit", type=int, default=0, help="random train subset, for smoke tests")
    p.add_argument("--eval-limit", type=int, default=0, help="random val subset, for smoke tests")
    p.add_argument("--resume", action="store_true", help="continue from <out>/last if it exists")
    args = p.parse_args()
    os.makedirs(args.out, exist_ok=True)
    with open(os.path.join(args.out, "args.json"), "w") as f:
        json.dump(vars(args), f, indent=1)

    set_seed(args.seed)
    model = AutoModelForImageTextToText.from_pretrained(
        args.model, revision=REVISIONS.get(args.model), dtype=torch.bfloat16, device_map="cuda"
    )
    if not args.no_grad_ckpt:
        model.gradient_checkpointing_enable(gradient_checkpointing_kwargs={"use_reentrant": False})
    model.enable_input_require_grads()
    set_seed(args.seed)  # LoRA, fusion MLP and dropout draw from the RNG
    if args.init_adapter:
        model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    else:
        # bins: the coordinate tokens' embedding rows are trained too (tied with the output layer)
        tokens = {"embed_tokens": list(range(prompts.BIN0, prompts.BIN0 + prompts.N_BINS))} if args.answer == "bins" else None
        model = get_peft_model(
            model,
            LoraConfig(
                r=args.lora_r, lora_alpha=args.lora_alpha, lora_dropout=args.lora_dropout, target_modules=LLM_LINEARS,
                trainable_token_indices=tokens,
            ),
        )
        # peft 0.21's disable_input_dtype_casting expects this flag on every tuner layer; TrainableTokensLayer lacks it
        for m in model.modules():
            if isinstance(m, BaseTunerLayer) and not hasattr(m, "cast_input_dtype_enabled"):
                m.cast_input_dtype_enabled = True
        if tokens:
            init_coordinate_tokens(model, load_processor(args.model, "left").tokenizer)
    fusion = None
    if args.modality == "fused":
        fusion = Fusion(
            model.get_base_model().model.visual, zero=args.fusion_zero, norm=args.fusion_norm, mode=args.fusion_mode
        )
        attach(model, fusion)
    early_exit = attach_early_exit(model, args.early_exit) if args.early_exit is not None else None
    params = [p for p in model.parameters() if p.requires_grad]
    groups = [{"params": params}]
    if fusion is not None:
        # Behind a zero gate most fusion gradients are below AdamW's default eps, which stalls them.
        fusion_params = [p for p in fusion.parameters() if p.requires_grad and p is not fusion.g]
        fusion_lr = args.fusion_lr or args.lr
        groups.append({"params": fusion_params, "lr": fusion_lr, "eps": args.fusion_eps})
        # g starts at zero and has to grow to ~0.1; the mlp's weights are ~0.01, so they need a much smaller lr.
        groups.append({"params": [fusion.g], "lr": args.gate_lr or fusion_lr, "eps": args.fusion_eps})
        params = params + fusion_params + [fusion.g]
    trainable = sum(p.numel() for p in params)
    processor = load_processor(args.model, "left", args.max_pixels)

    train = [r for ds in args.datasets for r in data.load(ds, "train")]
    if args.limit:
        train = random.Random(args.seed).sample(train, args.limit)
    val = [r for ds in args.datasets for r in data.load(ds, "val")]
    if args.eval_limit:
        val = random.Random(0).sample(val, args.eval_limit)
    rng = random.Random(args.seed)
    steps_per_epoch = len(grouped_batches(train, args.batch_size, random.Random())) // args.grad_accum
    total = args.epochs * steps_per_epoch
    stop = min(args.max_steps or total, total)
    opt = torch.optim.AdamW(groups, lr=args.lr, weight_decay=0.0)
    sched = get_cosine_schedule_with_warmup(opt, math.ceil(args.warmup * total), total)
    eval_modality = "rgbt" if args.modality == "rgbt_budget" else args.modality  # val at full thermal
    start = None
    if args.resume and os.path.isdir(os.path.join(args.out, "last")):
        last = os.path.join(args.out, "last")
        set_peft_model_state_dict(model, load_file(os.path.join(last, "adapter_model.safetensors")))
        if fusion is not None:
            fusion.load(os.path.join(last, "fusion.safetensors"))
        start = torch.load(os.path.join(last, "state.pt"), weights_only=False)
        opt.load_state_dict(start["opt"])
        sched.load_state_dict(start["sched"])
        torch.set_rng_state(start["cpu_rng"])
        torch.cuda.set_rng_state_all(start["cuda_rng"])
    log(args.out, {
        "trainable_params": trainable,
        "n_train": len(train),
        "n_val": len(val),
        "steps_per_epoch": steps_per_epoch,
        "total_steps": total,
        "stop": stop,
    })

    model.train()
    step, micro, loss_sum, n_log, t0 = 0, 0, 0.0, 0, time.time()
    epoch_idx, skip = 0, 0
    if start is not None:
        step, micro, epoch_idx, skip = start["step"], start["micro"], start["epoch_idx"], start["pos"]
        for _ in range(epoch_idx):
            grouped_batches(train, args.batch_size, rng)  # replay the data order of the finished epochs
        log(args.out, {"resumed_at_step": step})
        spacing = args.eval_every if step <= steps_per_epoch else args.eval_every_late
        if (step % spacing == 0 or step == stop) and step not in logged_val_steps(args.out):
            evaluate(
                model, fusion, processor, val, eval_modality, args.out, step, step / steps_per_epoch, early_exit,
                args.tir_max_pixels, args.answer,
            )
    torch.cuda.reset_peak_memory_stats()
    while step < stop:
        batches = grouped_batches(train, args.batch_size, rng)
        loader = DataLoader(
            train,
            batch_sampler=batches[skip:],
            collate_fn=partial(
                collate, processor=processor, modality=args.modality, tir_max_pixels=args.tir_max_pixels,
                answer_format=args.answer,
            ),
            num_workers=6,
        )
        pos, skip = skip, 0
        for batch in loader:
            pos += 1
            batch = batch.to("cuda")
            if fusion is not None:
                fusion.tir = (batch.pop("tir_pixel_values"), batch.pop("tir_grid_thw"))
            if early_exit is not None:
                early_exit.drop = image_span(batch["input_ids"], model.config, 0 if args.modality == "trgb" else 1)
            # LoRA weights stay fp32 for the optimizer; without this PEFT runs every adapter in fp32 (14% slower).
            with torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model), disable_input_dtype_casting(fusion, active=fusion is not None):
                loss = answer_loss(model, batch, args.bin_sigma) / args.grad_accum
            loss.backward()
            loss_sum += loss.item()
            micro += 1
            if micro % args.grad_accum:
                continue
            grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
            opt.step()
            sched.step()
            opt.zero_grad(set_to_none=True)
            step += 1
            n_log += 1
            epoch = step / steps_per_epoch
            if step % 10 == 0 or step == stop:
                log(args.out, {
                    "step": step,
                    "epoch": round(epoch, 3),
                    "loss": round(loss_sum / n_log, 4),
                    "lr": sched.get_last_lr()[0],
                    "grad_norm": round(grad_norm, 3),
                    "s_per_step": round((time.time() - t0) / n_log, 2),
                    "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
                })
                loss_sum, n_log, t0 = 0.0, 0, time.time()
            save = step % args.save_every == 0 or step == stop
            if save:
                model.save_pretrained(os.path.join(args.out, f"step-{step}"))
                if fusion is not None:
                    fusion.save(os.path.join(args.out, f"step-{step}", "fusion.safetensors"))
                save_state(args.out, model, fusion, opt, sched, step, micro, epoch_idx, pos)
            spacing = args.eval_every if step <= steps_per_epoch else args.eval_every_late
            evaluate_now = step % spacing == 0 or step == stop
            if evaluate_now:
                evaluate(
                    model, fusion, processor, val, eval_modality, args.out, step, epoch, early_exit, args.tir_max_pixels,
                    args.answer,
                )
            if save or evaluate_now:
                t0 = time.time()  # keep checkpoint and eval time out of s_per_step
            if step == stop:
                break
        epoch_idx += 1


if __name__ == "__main__":
    main()
