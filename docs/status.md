# Status

- Stage: S4 done except the weights upload. Final model S2 (two images); test Acc@0.5 88.50 / 87.79 / 83.22, above the best published number in all 12 cells. FP8 export, batch-1 latency, resolution sweep and TensorRT-LLM done.
- Best val Acc@0.5: S2 84.65 (HF) / 84.74 (TensorRT-LLM, 0.51 s per query); S2 FP8 84.15; S2 with thermal at 250k pixels, no retraining, 83.61 with 1,006 tokens; S1 rgb 81.94.
- Open: none after this PR. Weights to a private Hugging Face repo wait for the user's write token.
- Next (after S4, agreed): M1 second seed, per-sub-dataset models, RGB+RGB control, S3 ablations; M2 S2 with low-resolution thermal and a shorter answer format, FP8 under TensorRT-LLM. Qwen3.5-2B only if the user asks.
- Blocking: Hugging Face write token for the weights.
