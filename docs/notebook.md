# Notebook

## 2026-09-29 15:20  storage and environment
config: 100 GiB volume mounted at data/ (fstab by UUID, nofail); HF cache in data/hf; .venv/ and runs/ on the root disk
result: dataset 10.4 GB and the five sweep models 59.7 GB go on the volume (about 28 GiB left); root keeps about 60 GB free
decision: nothing on /ephemeral (wiped on shutdown). The paper's baseline checkpoints (254 GB) are not downloaded; the published numbers are the reference.
notes: torch 2.10.0+cu128, because causal-conv1d 1.7.0 has prebuilt cp311 wheels only up to torch 2.10. Checked that Qwen3.5 linear-attention layers bind to fla (chunk and fused-recurrent gated delta rule) and causal_conv1d, not the torch reference paths.
