import pytest
import torch

from thermoground.rl import completion_mask, group_advantages, reward

EOS, PAD = 9, 7


def test_completion_mask_keeps_the_first_eos_and_drops_padding():
    tokens = torch.tensor([[1, 2, EOS, PAD, PAD], [1, 2, 3, 4, 5], [EOS, PAD, PAD, PAD, PAD]])
    assert completion_mask(tokens, [EOS, PAD]).tolist() == [[1, 1, 1, 0, 0], [1, 1, 1, 1, 1], [1, 0, 0, 0, 0]]


def test_group_advantages_are_zero_for_flat_groups_and_centered_otherwise():
    adv = group_advantages(torch.tensor([0.5, 0.5, 0.5, 0.5, 0.0, 1.0, 0.0, 1.0]), 4)
    assert adv[:4].tolist() == [0, 0, 0, 0]
    assert adv[4:].sum().item() == pytest.approx(0, abs=1e-6)
    assert adv[5] > 0 > adv[4]


def test_reward_is_iou_in_pixels_and_zero_when_unparsed():
    rec = {"box": [64, 51, 320, 256]}
    assert reward('{"bbox_2d": [100, 100, 500, 500]}', rec, 640, 512) == pytest.approx(1, abs=0.01)
    assert reward("100 100 500 500", rec, 640, 512) == pytest.approx(1, abs=0.01)
    assert reward("no box here", rec, 640, 512) == 0
