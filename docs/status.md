# Status

- Stage: S3. The gated thermal residual failed the gate (val 81.15, tag s3-residual). Now piloting the thermal early-exit prefix: thermal image first, its tokens dropped after LLM layer 8 (runs/s3_ee8_pilot.sh, 800 steps, val at 400 and 800).
- Best val Acc@0.5 (merged, bf16): S2 84.65 (1,516 tokens, 2.68 samples/s); S2 with thermal dropped after layer 24, no retraining: 84.55 (2.87 samples/s); S1 rgb 81.94; S3 residual 81.15; S1 tir 76.23.
- Open: branch exp/s3-early-exit (issue #43), PR after the pilot. Issue #23 (S3) open until an S3 design passes the gate.
- Next: compare the pilot with S1 rgb (75.54 / 77.46) and S2 (78.15 / 80.07) at steps 400 / 800; k = 16 if k = 8 falls short of S2.
- Blocking: nothing.
