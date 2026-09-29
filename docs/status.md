# Status

- Stage: S1. S0 done (base Qwen3.5-4B). S1 rgb full run (runs/s1_rgb.sh) in progress, detached; S1 tir not started.
- Best val Acc@0.5: S1 rgb step 800: 77.46 overall (FLIR 74.34 / M3FD 79.17 / MFAD 78.74, weak light 74.56); zero-shot 67.81.
- Open: branch exp/s1-rgb (issue #11), no PR yet; runs/s1_rgb/ holds adapters every 200 steps and val-step*.jsonl.
- Next: decide at step 1,200 (flat vs step 800 -> stop and run a 1-epoch schedule; rising -> continue); then S1 tir (smoke, pilot, full).
- Blocking: nothing.
