import copy
from types import SimpleNamespace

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


def image_span(input_ids, config, index):
    """Bool mask of the index-th image of each row: its vision_start, pad and vision_end tokens."""
    starts = (input_ids == config.vision_start_token_id).cumsum(-1)
    ends = input_ids == config.vision_end_token_id
    return (starts == index + 1) & (ends.cumsum(-1) - ends.long() == index)


def _mask(valid, q_len):
    """Boolean sdpa mask: causal over the last q_len of the valid keys; each query always sees itself."""
    k_len = valid.shape[1]
    q = torch.arange(q_len, device=valid.device)[:, None] + k_len - q_len
    k = torch.arange(k_len, device=valid.device)[None]
    return ((k <= q)[None, None] & valid[:, None, None, :]) | (k == q)[None, None]


def attach_early_exit(model, k):
    """Drop one image's tokens after LLM layer k; the other tokens keep their positions.

    The caller sets state.drop to the (batch, seq) mask of tokens to drop before each prefill (or
    training forward); decode steps reuse what the prefill kept. Rows must drop the same number of
    tokens (same image size).
    """
    from transformers.cache_utils import DynamicCache
    from transformers.models.qwen3_5.modeling_qwen3_5 import Qwen3_5ModelOutputWithPast

    base = model.get_base_model() if hasattr(model, "get_base_model") else model
    text = base.model.language_model
    # generate() reads the cached length from the first attention layer, so that layer must keep the full sequence.
    assert k > text.config.layer_types.index("full_attention"), k
    state = SimpleNamespace(k=k, drop=None, keep=None, prompt_len=0)

    def forward(input_ids=None, attention_mask=None, position_ids=None, past_key_values=None, inputs_embeds=None,
                use_cache=None, **kwargs):
        if inputs_embeds is None:
            inputs_embeds = text.embed_tokens(input_ids)
        if use_cache and past_key_values is None:
            past_key_values = DynamicCache(config=text.config)
        b, n = inputs_embeds.shape[:2]
        past = past_key_values.get_seq_length() if past_key_values is not None else 0
        if position_ids is None:
            position_ids = (torch.arange(n, device=inputs_embeds.device) + past).view(1, 1, -1).expand(4, b, -1)
        elif position_ids.ndim == 2:
            position_ids = position_ids[None].expand(4, -1, -1)
        text_pos = None
        if position_ids.shape[0] == 4:  # generate() passes text positions first; a plain forward only the 3 mrope rows
            text_pos, position_ids = position_ids[0], position_ids[1:]
        valid = attention_mask.bool() if attention_mask is not None else torch.ones(b, n, dtype=torch.bool,
                                                                                  device=inputs_embeds.device)
        if state.drop is not None and n == state.drop.shape[1]:  # prefill or training forward
            state.keep, state.prompt_len = ~state.drop.to(valid.device), n
        short = None
        if state.keep is not None:
            p = state.prompt_len
            short = torch.cat([valid[:, :p][state.keep].view(b, -1), valid[:, p:]], 1)
        h = inputs_embeds
        cos, sin = text.rotary_emb(h, position_ids)
        full_attn, linear = _mask(valid, n), (valid[:, -n:] if n > 1 else None)
        for i, layer in enumerate(text.layers[: text.config.num_hidden_layers]):
            if i == state.k and short is not None:
                if n == state.prompt_len:
                    keep = state.keep
                    h, cos, sin = (t[keep].view(b, -1, t.shape[-1]) for t in (h, cos, sin))
                    if text_pos is not None:
                        text_pos = text_pos[keep].view(b, -1)
                m = h.shape[1]
                full_attn, linear = _mask(short, m), (short[:, -m:] if m > 1 else None)
            is_full = text.config.layer_types[i] == "full_attention"
            h = layer(h, position_embeddings=(cos, sin), attention_mask=full_attn if is_full else linear,
                      position_ids=text_pos, past_key_values=past_key_values, use_cache=use_cache, **kwargs)
        return Qwen3_5ModelOutputWithPast(last_hidden_state=text.norm(h), past_key_values=past_key_values)

    text.forward = forward
    return state
