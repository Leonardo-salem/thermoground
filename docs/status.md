# Status

- Stage: S3. Full run of the gated thermal residual (runs/s3_fused.sh, z = v_rgb + g * v_tir, from scratch) in progress; val at step 400/800/1200: 76.38 / 79.43 / 78.30 (S1 rgb 75.54 / 77.46 / 79.23, S2 78.15 / 80.07 / 81.89).
- Best val Acc@0.5 (merged, bf16): S2 84.65 (1,516 tokens); S1 rgb 81.94; S1 tir 76.23.
- Open: branch exp/s3-fusion (PR #32, not merged); feat/resume (issue #37, needs a kill-and-resume smoke test before merging); feat/early-exit (issue #38, needs its GPU tests before merging).
- Next: user-approved rule at step 1600: if S3 <= S1 rgb at step 1600 (79.38), stop it, run tests/test_fusion.py::test_early_exit, run the S2 drop-thermal-after-layer-k diagnostic (k = 4, 8, 16, 24; eval.py --adapter runs/s2_rgbt/step-3324 --modality rgbt --early-exit k), then a thermal-first early-exit pilot (k=8). Otherwise let S3 finish (~18:40 UTC), then gate vs S2 (>= 84.65 overall, > 82.71 weak).
- Blocking: nothing.
