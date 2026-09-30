# Status

- Stage: S1. S1 rgb done (gate passed); S1 tir next (smoke, pilot, full run).
- Best val Acc@0.5: S1 rgb step 3324, merged: 81.94 overall (FLIR 78.95 / M3FD 82.14 / MFAD 83.36, weak light 79.07); zero-shot rgb 67.81, tir 55.81.
- Open: none after the S1 rgb PR merges; next branch exp/s1-tir.
- Next: S1 tir with the S1 rgb config; then S2 (rgb+tir as two images; needs gradient checkpointing or batch 1 for memory).
- Blocking: nothing.
