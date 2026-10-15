import argparse
import json
import math
import os
import random
import time
from concurrent.futures import ThreadPoolExecutor

os.environ.setdefault("TOKENIZERS_PARALLELISM", "false")

import torch
from peft import PeftModel, set_peft_model_state_dict
from peft.helpers import disable_input_dtype_casting
from safetensors.torch import load_file
from transformers import AutoModelForImageTextToText, set_seed

from thermoground import REVISIONS, data, prompts
from thermoground.eval import end_ids, iou, load_images, load_processor
from thermoground.train import evaluate, log, logged_val_steps, save_state


def completion_mask(tokens, eos_ids):
    """1 up to and including the first end-of-turn token of each row, 0 after it (generate pads finished rows)."""
    is_eos = torch.isin(tokens, torch.tensor(eos_ids, device=tokens.device))
    after = (is_eos.cumsum(1) - is_eos.long()) > 0
    return (~after).long()


def group_advantages(rewards, group):
    """GRPO: each reward relative to the other samples of its prompt; groups with no spread get zero."""
    r = rewards.view(-1, group)
    std = r.std(1, keepdim=True)
    adv = (r - r.mean(1, keepdim=True)) / (std + 1e-4)
    return torch.where(std > 1e-6, adv, torch.zeros_like(adv)).flatten()


def reward(text, rec, w, h):
    box = prompts.parse_box(text)
    return iou(prompts.from_model(box, w, h), rec["box"]) if box else 0.0


def main():
    p = argparse.ArgumentParser()
    p.add_argument("--model", default="Qwen/Qwen3.5-4B")
    p.add_argument("--init-adapter", required=True, help="SFT adapter to start from (S2)")
    p.add_argument("--out", required=True)
    p.add_argument("--prompts", type=int, default=2, help="prompts per step")
    p.add_argument("--group", type=int, default=8, help="sampled answers per prompt")
    p.add_argument("--temperature", type=float, default=1.0)
    p.add_argument("--lr", type=float, default=1e-5)
    p.add_argument("--warmup", type=int, default=10)
    p.add_argument("--steps", type=int, default=300)
    p.add_argument("--micro", type=int, default=1, help="sequences per forward/backward")
    p.add_argument("--seed", type=int, default=0)
    p.add_argument("--save-every", type=int, default=50)
    p.add_argument("--eval-every", type=int, default=150)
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
    model = PeftModel.from_pretrained(model, args.init_adapter, is_trainable=True)
    # Dropout off for sampling and for the update alike, so the update is exactly on-policy.
    model.eval()
    params = [p for p in model.parameters() if p.requires_grad]
    opt = torch.optim.AdamW(params, lr=args.lr, weight_decay=0.0)
    sched = torch.optim.lr_scheduler.LambdaLR(opt, lambda s: min(1.0, (s + 1) / args.warmup))
    processor = load_processor(args.model, "left")
    tok = processor.tokenizer
    eos_ids = end_ids(processor)

    train = [r for ds in data.DATASETS for r in data.load(ds, "train")]
    rng = random.Random(args.seed)
    rng.shuffle(train)
    if args.limit:
        train = train[: args.limit]
    val = [r for ds in data.DATASETS for r in data.load(ds, "val")]
    if args.eval_limit:
        val = random.Random(0).sample(val, args.eval_limit)

    step = 0
    last = os.path.join(args.out, "last")
    if args.resume and os.path.isdir(last):
        set_peft_model_state_dict(model, load_file(os.path.join(last, "adapter_model.safetensors")))
        state = torch.load(os.path.join(last, "state.pt"), weights_only=False)
        opt.load_state_dict(state["opt"])
        sched.load_state_dict(state["sched"])
        torch.set_rng_state(state["cpu_rng"])
        torch.cuda.set_rng_state_all(state["cuda_rng"])
        step = state["step"]
        log(args.out, {"resumed_at_step": step})
    log(args.out, {"trainable_params": sum(p.numel() for p in params), "n_train": len(train), "n_val": len(val)})

    pool = ThreadPoolExecutor(8)
    t0 = time.time()
    while step < args.steps:
        start = step * args.prompts % len(train)
        batch = [train[(start + i) % len(train)] for i in range(args.prompts)]
        images = list(pool.map(lambda r: load_images(r, "rgbt"), batch))
        texts = [
            processor.apply_chat_template(
                prompts.messages(r["expr"], 2), tokenize=False, add_generation_prompt=True, enable_thinking=False
            )
            for r in batch
        ]
        g = args.group
        inputs = processor(
            text=[t for t in texts for _ in range(g)], images=[im for ims in images for _ in range(g) for im in ims],
            padding=True, return_tensors="pt",
        ).to("cuda")
        with torch.no_grad(), torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model):
            out = model.generate(
                **inputs, max_new_tokens=40, do_sample=True, temperature=args.temperature, top_p=1.0, top_k=0,
                eos_token_id=eos_ids, pad_token_id=tok.pad_token_id,
            )
        n_prompt = inputs["input_ids"].shape[1]
        comp = out[:, n_prompt:]
        mask = completion_mask(comp, eos_ids)
        answers = tok.batch_decode(comp, skip_special_tokens=True)
        sizes = [ims[0].size for ims in images]
        rewards = torch.tensor(
            [reward(a, batch[i // g], *sizes[i // g]) for i, a in enumerate(answers)], device="cuda"
        )
        adv = group_advantages(rewards, g)

        # Policy gradient on the sampled answers; one update per batch of samples, so no ratio or clipping.
        n_seq = out.shape[0]
        per_image = inputs["image_grid_thw"].prod(-1)
        patch_end = per_image.cumsum(0)
        loss_sum = 0.0
        for i in range(0, n_seq, args.micro):
            j = min(i + args.micro, n_seq)
            if not adv[i:j].any():
                continue
            # pixel_values holds the patches of all images in order, two images per sequence
            lo = int(patch_end[2 * i - 1]) if i else 0
            hi = int(patch_end[2 * j - 1])
            k = comp.shape[1]
            with torch.autocast("cuda", dtype=torch.bfloat16), disable_input_dtype_casting(model):
                logits = model(
                    input_ids=out[i:j],
                    attention_mask=torch.cat([inputs["attention_mask"][i:j], mask[i:j]], 1),
                    mm_token_type_ids=torch.cat([inputs["mm_token_type_ids"][i:j], torch.zeros_like(mask[i:j])], 1),
                    pixel_values=inputs["pixel_values"][lo:hi],
                    image_grid_thw=inputs["image_grid_thw"][2 * i : 2 * j],
                    logits_to_keep=k + 1,
                ).logits[:, :-1].float()
            logp = torch.log_softmax(logits, -1).gather(-1, comp[i:j, :, None]).squeeze(-1)
            m = mask[i:j].float()
            seq_logp = (logp * m).sum(1) / m.sum(1).clamp(min=1)
            loss = -(adv[i:j] * seq_logp).sum() / n_seq
            loss.backward()
            loss_sum += loss.item()
        grad_norm = torch.nn.utils.clip_grad_norm_(params, 1.0).item()
        opt.step()
        sched.step()
        opt.zero_grad(set_to_none=True)
        step += 1

        if step % 5 == 0 or step == args.steps:
            groups = rewards.view(-1, g)
            log(args.out, {
                "step": step,
                "loss": round(loss_sum, 4),
                "reward": round(rewards.mean().item(), 4),
                "hit50": round((rewards >= 0.5).float().mean().item(), 3),
                "flat_groups": int((groups.std(1) <= 1e-6).sum()),
                "len": round(mask.sum(1).float().mean().item(), 1),
                "lr": sched.get_last_lr()[0],
                "grad_norm": round(grad_norm, 3),
                "s_per_step": round((time.time() - t0) / 5, 2),
                "peak_mem_gb": round(torch.cuda.max_memory_allocated() / 2**30, 2),
            })
            t0 = time.time()
        if step % args.save_every == 0 or step == args.steps:
            model.save_pretrained(os.path.join(args.out, f"step-{step}"))
            save_state(args.out, model, None, opt, sched, step, 0, 0, step)
        if (step % args.eval_every == 0 or step == args.steps) and step not in logged_val_steps(args.out):
            evaluate(model, None, processor, val, "rgbt", args.out, step, 0.0)
            model.eval()  # evaluate() leaves the model in train mode
            t0 = time.time()


if __name__ == "__main__":
    main()
