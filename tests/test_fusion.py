import os
import random

import pytest
import torch

from thermoground import REVISIONS, data, prompts
from thermoground.eval import load_images, load_processor, tir_inputs
from thermoground.fusion import Fusion, attach

BASE = "Qwen/Qwen3.5-4B"
S1_RGB = os.path.join(os.path.dirname(__file__), "..", "runs", "s1_rgb", "step-3324")


@pytest.mark.skipif(
    not torch.cuda.is_available() or not os.path.isdir(S1_RGB), reason="needs a GPU and the S1 rgb adapter"
)
@pytest.mark.parametrize(
    "zero,norm,mode", [("gate", False, "mlp"), ("out", False, "mlp"), ("out", True, "mlp"), ("gate", False, "add")]
)
def test_fusion_at_init_matches_s1_rgb(tmp_path, zero, norm, mode):
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    model = AutoModelForImageTextToText.from_pretrained(BASE, revision=REVISIONS[BASE], dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, S1_RGB).eval()
    proc = load_processor(BASE, "left")
    recs = random.Random(0).sample(data.load("flir", "val"), 2)
    ims = [load_images(r, "fused") for r in recs]
    texts = [
        proc.apply_chat_template(
            prompts.messages(r["expr"], 1), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        for r in recs
    ]
    batch = proc(text=texts, images=[i[0] for i in ims], padding=True, return_tensors="pt").to("cuda")

    with torch.no_grad():
        ref = model(**batch).logits
        fusion = Fusion(model.get_base_model().model.visual, zero=zero, norm=norm, mode=mode)
        attach(model, fusion)
        fusion.tir = tir_inputs(proc, [i[1] for i in ims])
        assert torch.equal(model(**batch).logits, ref)
        fusion.g.fill_(0.1)
        if mode == "mlp":
            torch.nn.init.normal_(fusion.mlp[2].weight, std=0.01)
        assert not torch.equal(model(**batch).logits, ref)

    trainable = {n for n, p in fusion.named_parameters() if p.requires_grad}
    assert "g" in trainable and (mode == "add" or any(n.startswith("mlp.") for n in trainable))
    assert any("lora_" in n for n in trainable)
    assert not any(n.startswith("tir_visual.") and "lora_" not in n for n in trainable)

    fusion.save(tmp_path / "fusion.safetensors")
    other = Fusion(model.get_base_model().model.visual, zero=zero, norm=norm, mode=mode)
    other.load(tmp_path / "fusion.safetensors")
    for k, v in fusion.trainable_state().items():
        assert torch.equal(other.state_dict()[k], v), k


S2 = os.path.join(os.path.dirname(__file__), "..", "runs", "s2_rgbt", "step-3324")


@pytest.mark.skipif(not torch.cuda.is_available() or not os.path.isdir(S2), reason="needs a GPU and the S2 adapter")
def test_early_exit():
    from peft import PeftModel
    from transformers import AutoModelForImageTextToText

    from thermoground.fusion import attach_early_exit, image_span

    model = AutoModelForImageTextToText.from_pretrained(BASE, revision=REVISIONS[BASE], dtype=torch.bfloat16, device_map="cuda")
    model = PeftModel.from_pretrained(model, S2).merge_and_unload().eval()
    proc = load_processor(BASE, "left")
    recs = data.load("flir", "val")[:2]  # same image size, so both rows drop as many tokens
    texts = [
        proc.apply_chat_template(
            prompts.messages(r["expr"], 2), tokenize=False, add_generation_prompt=True, enable_thinking=False
        )
        + '{"bbox_2d": [1'
        for r in recs
    ]
    images = [im for r in recs for im in load_images(r, "rgbt")]
    batch = proc(text=texts, images=images, padding=True, return_tensors="pt").to("cuda")
    span = image_span(batch["input_ids"], model.config, 1)
    assert span.sum(1).tolist()[0] == span.sum(1).tolist()[1] > 300

    with torch.no_grad():
        ref = model(**batch).logits.float()
        state = attach_early_exit(model, model.config.text_config.num_hidden_layers)
        state.drop = span
        same = model(**batch).logits.float()
        valid = batch["attention_mask"].bool()  # padded positions differ and are never read
        assert torch.equal(same[valid], ref[valid])

        # with a real drop, generate's prefill + cached decode equals one forward over prompt + 4 generated tokens
        state.k = 8
        state.drop = span
        gen = model.generate(**batch, max_new_tokens=5, do_sample=False, output_logits=True, return_dict_in_generate=True)
        cached = torch.stack(gen.logits, 1).float()
        b = len(recs)
        longer = dict(
            batch,
            input_ids=gen.sequences[:, :-1],
            attention_mask=torch.cat([batch["attention_mask"], batch["attention_mask"].new_ones(b, 4)], 1),
            mm_token_type_ids=torch.cat([batch["mm_token_type_ids"], batch["mm_token_type_ids"].new_zeros(b, 4)], 1),
        )
        state.drop = torch.cat([span, torch.zeros(b, 4, dtype=torch.bool, device="cuda")], 1)
        full = model(**longer).logits[:, -5:].float()
        assert torch.equal(full.argmax(-1), cached.argmax(-1))
        assert (full - cached).abs().max() < 0.05 * full.abs().max()
