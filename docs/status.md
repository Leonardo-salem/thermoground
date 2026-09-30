# Status

- Stage: S2 next. S1 done: gate passed for rgb and tir.
- Best val Acc@0.5 (merged, bf16): S1 rgb 81.94 (FLIR 78.95 / M3FD 82.14 / MFAD 83.36, weak 79.07); S1 tir 76.23 (81.41 / 75.60 / 73.81, weak 73.24). RGB-or-TIR oracle 87.84.
- Open: none after the S1 tir PR merges; tags s0, s1-rgb, s1-tir.
- Next: S2 = rgb+tir as two images with the same script (--modality rgbt); check memory first (twice the visual tokens).
- Blocking: nothing.
