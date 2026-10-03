import argparse
import json
import os

from PIL import Image, ImageStat

from thermoground.eval import summarize

BUDGETS = ("none", "tir65k", "tir250k", "full")  # eval_<name> runs written by runs/m2_token_budget_evals.sh


def key(r):
    return r["dataset"], r["rgb"], r["expr"], tuple(r["box"])


def brightness(path):
    """Mean luminance of the RGB image, 0 to 255."""
    return ImageStat.Stat(Image.open(path).convert("L")).mean[0]


def main():
    p = argparse.ArgumentParser(description="Score thermal-budget policies offline from per-budget val predictions.")
    p.add_argument("--run", default="runs/m2_token_budget")
    args = p.parse_args()

    runs = {}
    for b in BUDGETS:
        with open(os.path.join(args.run, f"eval_{b}", "predictions.jsonl")) as f:
            runs[b] = {key(r): r for r in map(json.loads, f)}
    keys = list(runs["none"])
    cache = os.path.join(args.run, "brightness.json")
    if os.path.exists(cache):
        light = json.load(open(cache))
    else:
        light = {r["rgb"]: brightness(r["rgb"]) for r in runs["none"].values()}
        json.dump(light, open(cache, "w"))
    # thermal tokens of a budget = its visual tokens minus the RGB-only run's
    tir = {b: {k: runs[b][k]["vis_tokens"] - runs["none"][k]["vis_tokens"] for k in keys} for b in BUDGETS}

    def score(name, choose):
        rows = [runs[choose(k)][k] for k in keys]
        weak = [r for r in rows if r["light"] in ("weak", "very_weak")]
        tokens = sum(tir[choose(k)][k] for k in keys) / len(keys)
        print(f"{name:42s} acc50 {summarize(rows)['acc50']:6.2f}  weak {summarize(weak)['acc50']:6.2f}  "
              f"thermal tokens {tokens:6.1f}")

    for b in BUDGETS:
        score(f"fixed: {b}", lambda k, b=b: b)
    score("light label: weak/very weak -> full", lambda k: "full" if runs["none"][k]["light"] in ("weak", "very_weak") else "none")
    values = sorted(light.values())
    for q in (0.25, 0.5, 0.75):
        t = values[int(q * (len(values) - 1))]
        for dark, bright in (("full", "none"), ("full", "tir65k"), ("tir250k", "none"), ("full", "tir250k")):
            score(f"brightness < {t:5.1f} (q{int(q * 100)}): {dark} / {bright}",
                  lambda k, t=t, dark=dark, bright=bright: dark if light[k[1]] < t else bright)


if __name__ == "__main__":
    main()
