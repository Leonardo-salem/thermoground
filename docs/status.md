# Status

- Stage: S3, stopped for a decision. Three designs at RGB-only accuracy: gated thermal residual (full run, val 81.15), early exit k = 8 (pilot, 76.77 at step 800) and k = 16 (77.66 at step 800); S1 rgb 77.46 and S2 80.07 at step 800.
- Best val Acc@0.5 (merged, bf16): S2 84.65 (1,516 tokens, 2.68 samples/s); S2 with thermal dropped after layer 24, no retraining: 84.55 (2.87 samples/s); S1 rgb 81.94; S3 residual 81.15; S1 tir 76.23.
- Open: issue #23 (S3). Everything else merged; GPU idle.
- Next, for the user to choose: (a) S2 with the thermal image at reduced resolution (~950 tokens instead of 1,516), 800-step pilot then full run; (b) S2 plus the layer-24 drop as the final model, S3 written up as analysis, S4 now; (c) thermal-first without a drop as the order control, for the paper.
- Blocking: the S3 decision.
