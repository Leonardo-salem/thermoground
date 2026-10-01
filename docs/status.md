# Status

- Stage: S3 paused, waiting for a decision. S0-S2 done; S2 gate passed.
- Best val Acc@0.5 (merged, bf16): S2 84.65 (FLIR 85.69 / M3FD 83.93 / MFAD 84.24, weak 82.71; 1,516 tokens, 2.68 samples/s); S1 rgb 81.94; S1 tir 76.23.
- Open: branch exp/s3-fusion (issue #23) with seven S3 pilots in the notebook; PR open, not merged (gate not reached).
- Next: user decides between S2 as the main model (S3 as a negative result), S2 with a lower-resolution thermal image, or another fusion design; then S4.
- Blocking: S3 failed to beat S1 rgb in seven pilots after real changes (plan's stop-and-wait rule).
