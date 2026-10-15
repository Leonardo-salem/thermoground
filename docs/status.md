# Status

- Stage: Phase 1 done (tag s4-final); after-S4 plan and the 14-15 Oct plan done: per-sub-dataset S2, efficient (fast) model with test read, speed track (GPU preprocessing kept; prefix reuse, coordinate tokens, RL pilot tried and dropped), aerial benchmark search (none exists).
- Best results: S2 test 88.50 / 87.79 / 83.22 (val 84.65), one model per sub-dataset 87.60 / 87.71 / 83.95; fast model (250k thermal, plain answers) test 86.60 / 86.39 / 82.96 at 264 ms per query (FP8, TensorRT-LLM, GPU preprocessing) vs 511 ms for S2; all three above the best published number in all 12 cells.
- Open: nothing after the PR "M2: finish the efficient model and read test" merges.
- Next, to decide with the user: Phase 2 (simulator or aerial benchmark), the learned thermal token budget (next phase, paper novelty), paper finishing and arXiv (needs the user's arXiv account and an endorser), public repo and weights (HF token).
- Blocking: no agreed GPU job left; the VM should be hibernated (a stopped VM still bills on Hyperstack). No off-VM copy of the adapters yet.
