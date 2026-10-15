import random

import pytest

from thermoground.eval import iou
from thermoground.prompts import BIN0, MAX_EXPR_CHARS, N_BINS, answer_ids, box_from_ids, from_model, messages, parse_box, to_model

# FLIR, M3FD, MFAD native sizes, plus an odd M3FD size
SIZES = [(640, 512), (1024, 768), (1280, 960), (780, 420)]


def test_iou_known_cases():
    assert iou([0, 0, 10, 10], [0, 0, 10, 10]) == 1
    assert iou([0, 0, 10, 10], [5, 0, 15, 10]) == pytest.approx(50 / 150)
    assert iou([0, 0, 10, 10], [2, 2, 8, 8]) == pytest.approx(36 / 100)
    assert iou([0, 0, 10, 10], [10, 0, 20, 10]) == 0
    assert iou([0, 0, 10, 10], [20, 20, 30, 30]) == 0
    assert iou([10, 10, 0, 0], [0, 0, 10, 10]) == 0


def test_parse_plain_json():
    assert parse_box('{"bbox_2d": [10, 20, 30, 40]}') == [10, 20, 30, 40]


def test_parse_code_fence():
    text = '```json\n[\n  {"bbox_2d": [10, 20.5, 30, 40], "label": "car"}\n]\n```'
    assert parse_box(text) == [10, 20.5, 30, 40]


def test_parse_takes_the_box_after_bbox_2d():
    assert parse_box('Image [1, 2, 3, 4]. {"bbox_2d": [5, 6, 7, 8]}') == [5, 6, 7, 8]


@pytest.mark.parametrize(
    "text", ["", "The object is not visible.", '{"bbox_2d": [1, 2, 3]}', '{"bbox_2d": "none"}', "[1, 2, 3, 4, 5]"]
)
def test_parse_garbage(text):
    assert parse_box(text) is None


@pytest.mark.parametrize("w,h", SIZES)
def test_round_trip(w, h):
    rng = random.Random(0)
    for _ in range(200):
        x1, y1 = rng.uniform(0, w - 20), rng.uniform(0, h - 20)
        box = [x1, y1, rng.uniform(x1 + 8, w), rng.uniform(y1 + 8, h)]
        back = from_model(to_model(box, w, h), w, h)
        assert max(abs(a - b) for a, b in zip(box, back)) <= w / 1000 and iou(box, back) > 0.9


def test_from_model_clamps_to_image():
    assert from_model([-5, -5, 1010, 1200], 640, 512) == [0, 0, 640, 512]


def test_long_expressions_are_capped():
    text = messages("a" * 10_000, 1)[0]["content"][-1]["text"]
    assert len(text) < MAX_EXPR_CHARS + 200


def test_test_metrics_per_subset():
    from thermoground.eval import metrics

    def row(subsets, iou):
        return {"dataset": "flir", "split": "test", "subsets": subsets, "light": "normal", "iou": iou, "pred": [0, 0, 1, 1]}

    rows = [row(["test", "testA"], 0.9), row(["test", "testB"], 0.2), row(["testB"], 0.8), row(["test", "testC"], 0.6)]
    m = metrics(rows)["flir"]
    assert (m["test"]["n"], m["test"]["acc50"]) == (3, 66.67)
    assert (m["testA"]["n"], m["testB"]["n"], m["testC"]["n"]) == (1, 2, 1)
    assert m["testB"]["acc50"] == 50.0 and m["all"]["n"] == 4


def test_tir_max_pixels_shrinks_only_the_thermal_image():
    from thermoground import data
    from thermoground.eval import load_images

    rec = data.load("mfad", "val")[0]
    rgb, tir = load_images(rec, "rgbt", tir_max_pixels=250_000)
    assert rgb.size == (1280, 960) and abs(tir.size[0] * tir.size[1] - 250_000) < 2_000
    assert abs(tir.size[0] / tir.size[1] - 4 / 3) < 0.01


def test_rgbrgb_control_shows_the_rgb_image_twice():
    from thermoground import data
    from thermoground.eval import load_images

    rec = data.load("flir", "val")[0]
    a, b = load_images(rec, "rgbrgb")
    rgb = load_images(rec, "rgb")[0]
    assert a.tobytes() == b.tobytes() == rgb.tobytes() and a is not b
    # same prompt as S2: only the pixels of image 2 differ
    assert messages(rec["expr"], 2) == messages(rec["expr"], 2, tir_first=False)
    assert "image 2 is a thermal infrared image" in messages(rec["expr"], 2)[0]["content"][-1]["text"]


def test_thermal_budget_draws_every_budget():
    import random

    from thermoground import data
    from thermoground.train import TIR_BUDGETS, budget_images

    rec = data.load("mfad", "val")[0]
    random.seed(0)
    seen = set()
    for _ in range(40):
        ims = budget_images(rec)
        seen.add(0 if len(ims) == 1 else ims[1].size[0] * ims[1].size[1])
    assert len(seen) == len(TIR_BUDGETS)
    assert 0 in seen and 1280 * 960 in seen  # none, and the full image as in S2


def test_plain_answer_round_trip():
    from thermoground.prompts import answer_text

    w, h = 640, 512
    box = [100, 50, 300, 400]
    text = answer_text(box, w, h, "plain")
    assert text == "156 98 469 781" and len(text.split()) == 4
    back = from_model(parse_box(text), w, h)
    assert iou(box, back) > 0.98
    assert "four box coordinates" in messages("a car", 2, answer="plain")[0]["content"][-1]["text"]


@pytest.mark.parametrize("text", ["1 2 3", "1 2 3 4 5", "x1 y1 x2 y2", "box: 1 2"])
def test_plain_parser_needs_exactly_four_numbers(text):
    assert parse_box(text) is None


@pytest.mark.parametrize("w,h", SIZES)
def test_coordinate_tokens_round_trip(w, h):
    rng = random.Random(1)
    for _ in range(100):
        x1, y1 = rng.uniform(0, w - 2), rng.uniform(0, h - 2)
        box = [x1, y1, rng.uniform(x1 + 1, w), rng.uniform(y1 + 1, h)]
        ids = answer_ids(box, w, h)
        assert all(BIN0 <= i < BIN0 + N_BINS for i in ids)
        back = from_model(box_from_ids(ids + [0]), w, h)
        # same 0..1000 grid as the text formats: each coordinate within half a grid step
        assert all(abs(a - b) <= 0.5 * s / 1000 + 1e-9 for a, b, s in zip(back, box, (w, h, w, h)))


def test_coordinate_tokens_reject_other_ids():
    assert box_from_ids([BIN0, BIN0 + 5, 12, BIN0]) is None
    assert box_from_ids([BIN0, BIN0 + 5]) is None


def test_soft_coordinate_loss_prefers_near_misses():
    import torch

    from thermoground.train import answer_loss

    class Fake(torch.nn.Module):
        def __init__(self, logits):
            super().__init__()
            self.logits = logits

        def forward(self, logits_to_keep, **kwargs):
            return type("Out", (), {"logits": self.logits})

    vocab = BIN0 + N_BINS + 10
    end = 5  # stands in for <|im_end|>, the last label of every answer

    def loss_for(predicted):
        logits = torch.full((1, 3, vocab), -20.0)
        logits[0, 0, BIN0 + predicted] = 20.0
        logits[0, 1, end] = 20.0
        labels = torch.tensor([[-100, BIN0 + 500, end]])
        return answer_loss(Fake(logits), {"labels": labels}, bin_sigma=2.0).item()

    assert loss_for(500) < loss_for(502) < loss_for(520)
