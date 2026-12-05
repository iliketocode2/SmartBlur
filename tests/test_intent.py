import numpy as np

from smartblur.hands import FINGERTIPS
from smartblur.intent import held_score, select_held


def hand_with_tips_at(points: list[tuple[float, float]]) -> np.ndarray:
    """21-point hand far away from everything, with fingertips placed at `points`."""
    hand = np.full((21, 2), -1000.0, dtype=np.float32)
    for idx, p in zip(FINGERTIPS, points):
        hand[idx] = p
    return hand


BOX = np.array([100, 100, 200, 200], dtype=np.float32)


def test_held_score_counts_fingertips_inside_box():
    hand = hand_with_tips_at([(150, 150), (160, 160), (500, 500), (500, 500), (500, 500)])
    assert held_score(hand, BOX, expand=0.0) == 0.4


def test_expansion_catches_fingertips_just_outside_the_box():
    hand = hand_with_tips_at([(205, 150), (150, 205)] + [(500, 500)] * 3)
    assert held_score(hand, BOX, expand=0.0) == 0.0
    assert held_score(hand, BOX, expand=0.15) == 0.4


def test_select_held_returns_none_without_hands_or_boxes():
    assert select_held([], np.array([BOX]), ["cup"], [1]) is None
    assert select_held([hand_with_tips_at([(150, 150)] * 5)], np.zeros((0, 4)), [], []) is None


def test_select_held_ignores_excluded_classes():
    hand = hand_with_tips_at([(150, 150)] * 5)
    assert select_held([hand], np.array([BOX]), ["keyboard"], [7], excluded=["keyboard"]) is None


def test_select_held_requires_min_score():
    hand = hand_with_tips_at([(150, 150)] + [(500, 500)] * 4)   # 1 of 5 tips
    assert select_held([hand], np.array([BOX]), ["cup"], [7], min_score=0.4) is None


def test_select_held_prefers_smaller_box_on_tie():
    big = np.array([0, 0, 400, 400], dtype=np.float32)
    hand = hand_with_tips_at([(150, 150)] * 5)
    cand = select_held([hand], np.array([big, BOX]), ["book", "cup"], [1, 2])
    assert cand is not None and cand.track_id == 2 and cand.reason == "held"


def test_select_held_uses_best_hand():
    far = hand_with_tips_at([(900, 900)] * 5)
    near = hand_with_tips_at([(150, 150)] * 5)
    cand = select_held([far, near], np.array([BOX]), ["cup"], [3])
    assert cand is not None and cand.score == 1.0
