# Status

- Stage: S3 next. S2 done: gate passed (84.65 overall vs S1 rgb 81.94; weak light 82.71 vs 79.07).
- Best val Acc@0.5 (merged, bf16): S2 84.65 (FLIR 85.69 / M3FD 83.93 / MFAD 84.24), 1,516 tokens, 2.68 samples/s; S1 rgb 81.94 (758 tokens, 4.28 samples/s); S1 tir 76.23.
- Open: none after the S2 PR merges; tags s0, s1-rgb, s1-tir, s2.
- Next: S3 gated token fusion (fusion.py, test that init equals S1 rgb, smoke, pilot, full run with val every 400 steps), then the two ablations on a 1-epoch schedule.
- Blocking: nothing.
