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
    assert cand is not None and cand.track_id == 2 and cand.reason == "hand"


def test_select_held_uses_best_hand():
    far = hand_with_tips_at([(900, 900)] * 5)
    near = hand_with_tips_at([(150, 150)] * 5)
    cand = select_held([far, near], np.array([BOX]), ["cup"], [3])
    assert cand is not None and cand.score == 1.0


def test_thin_object_gets_minimum_margin():
    pen = np.array([300, 100, 306, 220], dtype=np.float32)          # 6 px wide marker
    # fingers wrapped around the barrel: tips ~10-15 px either side of it
    hand = hand_with_tips_at([(290, 150), (318, 140), (319, 160), (500, 500), (500, 500)])
    assert held_score(hand, pen, expand=0.15) == 0.0
    assert held_score(hand, pen, expand=0.15, min_px=20) == 0.6
    cand = select_held([hand], np.array([pen]), ["knife"], [4], min_px=20)
    assert cand is not None and cand.track_id == 4


# --- multi-cue evidence -----------------------------------------------------------

from smartblur.intent import (  # noqa: E402
    MotionHistory, ObjectEvidence, choose, contact_fraction, dilate_person, gather_evidence, landmarks_on_box,
)

BOXES = np.array([[100, 100, 200, 200], [400, 100, 450, 150]], dtype=np.float32)


def ev(index=0, tid=1, tips=0.0, lms=0, contact=0.0, motion=0.0):
    return ObjectEvidence(index, tid, "cup", tips, lms, contact, motion)


def test_partial_hand_landmarks_count_without_fingertips():
    hand = np.full((21, 2), -1000.0, dtype=np.float32)
    hand[[0, 1, 5, 9, 13]] = (150, 150)            # wrist + knuckles on the box, fingertips occluded
    assert held_score(hand, BOX) == 0.0
    assert landmarks_on_box(hand, BOX) == 5
    assert choose([ev(lms=5)], None, BOXES).reason == "hand"


def test_contact_alone_cannot_acquire_but_keeps_a_lock():
    assert choose([ev(contact=0.8)], None, BOXES) is None
    held = choose([ev(contact=0.8)], 1, BOXES)
    assert held is not None and held.reason == "contact"


def test_contact_plus_motion_acquires_without_a_hand():
    cand = choose([ev(contact=0.6, motion=0.05)], None, BOXES)
    assert cand is not None and cand.reason == "contact+motion"


def test_hand_cue_beats_contact_on_another_object():
    cand = choose([ev(0, 1, contact=0.9, motion=0.1), ev(1, 2, lms=6)], 1, BOXES)
    assert cand.track_id == 2 and cand.reason == "hand"


def test_contact_fraction_uses_mask_overlap():
    person = np.zeros((360, 640), np.float32)
    person[:, :150] = 1.0
    sil = dilate_person(person, px=0)
    mask = np.zeros((360, 640), bool)
    mask[100:200, 100:200] = True                   # left half overlaps the person
    assert abs(contact_fraction(mask, BOXES[0], sil) - 0.5) < 1e-6
    assert contact_fraction(None, BOXES[0], sil) > 0.45   # box fallback


def test_motion_history_reports_travel():
    m = MotionHistory(window=5, diag=100.0)
    for x in range(5):
        m.update([7], np.array([[x * 5, 0, x * 5 + 10, 10]], dtype=np.float32))
    assert abs(m.motion(7) - 0.2) < 1e-6           # 20 px travel / 100 px diagonal
    assert m.motion(99) == 0.0


def test_gather_evidence_skips_excluded_and_handles_no_hands():
    out = gather_evidence([], BOXES, ["cup", "keyboard"], [1, 2], excluded=["keyboard"])
    assert [e.track_id for e in out] == [1] and out[0].landmarks == 0


def test_edge_anchor_with_motion_acquires_and_keeps_lock():
    from smartblur.intent import touches_edge
    assert touches_edge(np.array([0, 100, 50, 200]), 640, 360, 10)        # left border
    assert touches_edge(np.array([300, 300, 350, 355]), 640, 360, 10)     # bottom border
    assert not touches_edge(np.array([300, 0, 350, 50]), 640, 360, 10)    # top doesn't count
    moving = ObjectEvidence(0, 5, "knife", 0.0, 0, 0.0, 0.05, edge=True)
    still = ObjectEvidence(0, 5, "knife", 0.0, 0, 0.0, 0.0, edge=True)
    assert choose([moving], None, BOXES).reason == "edge+motion"
    assert choose([still], None, BOXES) is None            # a static shelf object at the edge
    assert choose([still], 5, BOXES).reason == "edge"      # but a locked object stays locked
