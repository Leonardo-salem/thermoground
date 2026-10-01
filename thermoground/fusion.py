import copy

import torch
from peft import LoraConfig, inject_adapter_in_model
from peft.tuners.lora import LoraLayer
from safetensors.torch import load_file, save_file
from torch import nn

# Every linear layer of the TIR copy of the vision tower, merger included.
TIR_LINEARS = r".*(attn\.(qkv|proj)|mlp\.linear_fc[12]|merger\.linear_fc[12])"


class Fusion(nn.Module):
    """z = v_rgb + g * mlp([v_rgb ; v_tir]) on the merged visual tokens, zero at init.

    mode="add": z = v_rgb + g * v_tir with g starting at zero (no mlp); the gate's gradient is the
    thermal token itself rather than the output of an untrained mlp.

    zero="gate": g starts at zero (the plan's design). zero="out": the mlp's output layer starts at
    zero and g at one; the fused model is identical at init, but the output layer gets a usable
    gradient from the first step instead of one scaled by g.
    TIR goes through its own copy of the vision tower with LoRA, with the same preprocessing as RGB,
    so the two token grids line up. The RGB tower is untouched.
    """

    def __init__(self, visual, r=48, dropout=0.05, zero="gate", norm=False, mode="mlp"):
        super().__init__()
        h = visual.config.out_hidden_size
        self.tir_visual = copy.deepcopy(visual).requires_grad_(False)
        inject_adapter_in_model(
            LoraConfig(r=r, lora_alpha=2 * r, lora_dropout=dropout, target_modules=TIR_LINEARS), self.tir_visual
        )
        for name, p in self.tir_visual.named_parameters():
            if "lora_" in name:
                p.data = p.data.float()  # fp32 master weights, like the LLM adapters
        self.g = nn.Parameter(torch.zeros(h, device=visual.device))
        self.mode = mode
        if mode == "add":
            return
        # The merged tokens are ~0.1 in magnitude; normalising the mlp input gives its layers O(1) activations.
        self.norm = nn.LayerNorm(2 * h).to(visual.device) if norm else nn.Identity()
        self.mlp = nn.Sequential(nn.Linear(2 * h, h), nn.GELU(), nn.Linear(h, h)).to(visual.device)
        if zero == "out":
            nn.init.zeros_(self.mlp[2].weight)
            nn.init.zeros_(self.mlp[2].bias)
            nn.init.ones_(self.g)
        self.tir = None  # (pixel_values, image_grid_thw) of the TIR images in the current batch

    def forward(self, v_rgb, grid):
        pixel_values, tir_grid = self.tir
        assert torch.equal(grid.cpu(), tir_grid.cpu()), "RGB and TIR token grids differ"
        v_tir = self.tir_visual(
            pixel_values.to(v_rgb.device, self.tir_visual.dtype), grid_thw=tir_grid.to(v_rgb.device), return_dict=True
        ).pooler_output
        if self.mode == "add":
            d = v_tir.to(self.g.dtype)
        else:
            d = self.mlp(self.norm(torch.cat([v_rgb, v_tir.to(v_rgb.dtype)], -1).to(self.g.dtype)))
        return v_rgb + (self.g * d).to(v_rgb.dtype)

    def trainable_state(self):
        return {k: v for k, v in self.state_dict().items() if "lora_" in k or not k.startswith("tir_visual.")}

    def save(self, path):
        save_file({k: v.contiguous() for k, v in self.trainable_state().items()}, path)

    def load(self, path):
        missing = self.load_state_dict(load_file(path), strict=False).missing_keys
        assert all(k.startswith("tir_visual.") and "lora_" not in k for k in missing), missing

    def merge(self):
        for m in self.tir_visual.modules():
            if isinstance(m, LoraLayer):
                m.merge()


def attach(model, fusion):
    """Route the RGB image features through the fusion; the LLM sees one token per RGB patch group."""
    inner = model.get_base_model().model if hasattr(model, "get_base_model") else model.model
    rgb_features = inner.get_image_features

    def get_image_features(pixel_values, image_grid_thw=None, **kwargs):
        out = rgb_features(pixel_values, image_grid_thw, **kwargs)
        z = fusion(torch.cat(out.pooler_output), image_grid_thw)
        out.pooler_output = torch.split(z, [len(t) for t in out.pooler_output])
        return out

    inner.get_image_features = get_image_features
