# Status

- Stage: Phase 1 done (tag s4-final); after-S4 plan mostly done. 2026-10-14: per-sub-dataset S2 (the benchmark's protocol) done, test read once per model; plan for the remaining ~90 GPU-hours: second S2 seed + test, RL fine-tuning with an IoU reward, one combined efficient model, then the aerial benchmark search.
- Best val Acc@0.5: S2 84.65 (test 88.50 / 87.79 / 83.22, above the best published number in all 12 cells); one model per sub-dataset: test 87.60 / 87.71 / 83.95 (within a point of the union model, still above every published number); S2 under TensorRT-LLM 84.74 bf16 / 84.35 FP8 (511 / 451 ms per query).
- Open: nothing after PR "per-sub-dataset S2 runs" merges.
- Next: second S2 seed (resume runs/m1_s2_seed1.sh from step 1800, about 5.5 h with the test read) once the user approves the GPU time.
- Blocking: GPU budget approval for each job over an hour; Hugging Face write token for publishing the weights.
