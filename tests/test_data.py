import os

import pytest

from thermoground import data

# train, val, test, testA, testB, testC (paper Table 1, benchmark README)
COUNTS = {
    "flir": (7000, 608, 2104, 837, 640, 968),
    "m3fd": (3604, 168, 3776, 1232, 1094, 1848),
    "mfad": (16000, 1256, 4244, 789, 2452, 2544),
}


@pytest.mark.parametrize("sub", data.DATASETS)
def test_split_counts(sub):
    train, val, test = (data.load(sub, s) for s in ("train", "val", "test"))
    subsets = [sum(name in r["subsets"] for r in test) for name in ("test", "testA", "testB", "testC")]
    assert (len(train), len(val), *subsets) == COUNTS[sub]


@pytest.mark.parametrize("sub", data.DATASETS)
def test_subset_light_labels(sub):
    # testB is the night subset; the gates use the same labels on val as its proxy
    for r in data.load(sub, "test"):
        if "testB" in r["subsets"]:
            assert r["light"] in data.WEAK
        if "testA" in r["subsets"]:
            assert r["light"] not in data.WEAK


@pytest.mark.parametrize("sub", data.DATASETS)
def test_images_exist(sub):
    for split in ("train", "val", "test"):
        for r in data.load(sub, split):
            assert os.path.exists(r["rgb"]) and os.path.exists(r["tir"]), r["rgb"]
