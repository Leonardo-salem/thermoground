# Status

- Stage: Phase 1 done (S0-S4, tag s4-final); after-S4 plan mostly done: controls (RGB+RGB, thermal swap, second seed, Qwen3-VL, 224 px), low-res thermal (stopped at step 2400), token budgets (pilot), plain answers (pilot), FP8 in TensorRT-LLM; first paper draft in paper/ (CVPR 2027, paper deadline 16 Nov 2026).
- Best val Acc@0.5: S2 84.65 (test 88.50 / 87.79 / 83.22, above the best published number in all 12 cells); S2 under TensorRT-LLM 84.74 bf16 / 84.35 FP8 (511 / 451 ms per query); plain answers 80.46 vs 80.07 at step 800 (395 vs 511 ms); thermal at 250k pixels 83.76 vs 84.35 at step 2400.
- Open: nothing; all branches merged. The VM is stopped to save money (no GPU budget); every result is in docs/notebook.md and runs/ on the root disk.
- Next, when there is budget: finish the low-res thermal run (resume, about 1.5 h), combine 250k thermal + plain answers + FP8 into one efficient model, per-sub-dataset S2 (8-10 h), full token-budget run; paper polishing needs no GPU and can run on a laptop.
- Blocking: GPU budget; Hugging Face write token for publishing the weights.
