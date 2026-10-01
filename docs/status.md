# Status

- Stage: S3. The gated thermal residual (runs/s3_fused.sh) finished below RGB alone and failed the gate; next design is the thermal early-exit prefix (code merged, PR #41).
- Best val Acc@0.5 (merged, bf16): S2 84.65 (1,516 tokens, 2.68 samples/s); S1 rgb 81.94; S3 residual 81.15 (758 tokens, 3.64 samples/s); S1 tir 76.23.
- Open: feat/resume (issue #37; needs a kill-and-resume check before merging). Issue #23 (S3) stays open until an S3 design passes the gate.
- Next: S2 drop-thermal-after-layer-k diagnostic (runs/s2_early_exit.sh, k = 4/8/16/24), resume check, then the thermal-first early-exit pilot (k = 8, ~800 steps).
- Blocking: nothing.
