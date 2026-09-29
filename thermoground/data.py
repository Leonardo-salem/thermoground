import os

import torch

ROOT = os.path.join(os.path.dirname(os.path.dirname(os.path.abspath(__file__))), "data", "rgbt_ground")
DATASETS = ("flir", "m3fd", "mfad")
LIGHT = {1: "very_weak", 2: "weak", 3: "normal", 4: "strong"}
WEAK = ("very_weak", "weak")


def _read(sub, name):
    return torch.load(os.path.join(ROOT, f"rgbtvg_{sub}", f"rgbtvg_{sub}_{name}.pth"), weights_only=True)


def load(sub, split):
    """One dict per instance; box is x1, y1, x2, y2 in original pixels.

    The paper scores test, testA, testB and testC each from its own file, and the testA/testB
    files hold 18 instances that test.pth lacks. So split="test" returns the union, and
    "subsets" lists every file an instance appears in.
    """
    files = ("test", "testA", "testB", "testC") if split == "test" else (split,)
    recs = {}
    for name in files:
        for f, _, (x, y, w, h), expr, light, *_ in _read(sub, name):
            key = (f, x, y, w, h, expr)
            if key not in recs:
                recs[key] = {
                    "dataset": sub,
                    "split": split,
                    "subsets": [],
                    "rgb": os.path.join(ROOT, "image_data", sub, "rgb", f),
                    "tir": os.path.join(ROOT, "image_data", sub, "ir", f),
                    "expr": expr,
                    "box": [x, y, x + w, y + h],
                    "light": LIGHT[light],
                }
            recs[key]["subsets"].append(name)
    return list(recs.values())
