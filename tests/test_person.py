import numpy as np

from smartblur.person import other_person_boxes, primary_person


def blob(alpha, x1, y1, x2, y2):
    alpha[y1:y2, x1:x2] = 1.0


def scene():
    a = np.zeros((360, 640), np.float32)
    blob(a, 200, 50, 400, 360)      # the user
    return a


PASSER_BY_BOX = np.array([[510, 140, 570, 359]], np.float32)


def test_drops_region_inside_another_persons_box():
    a = scene()
    blob(a, 520, 150, 560, 359)
    out = primary_person(a, other_person_boxes=PASSER_BY_BOX, feather_px=0)
    assert out[200, 300] == 1.0 and out[250, 540] == 0.0


def test_without_a_person_detection_nothing_is_dropped():
    a = scene()
    blob(a, 520, 150, 560, 300)     # could be a passer-by OR the user's hand: don't guess
    assert primary_person(a) is a


def test_keeps_users_hand_even_inside_a_person_box():
    a = scene()
    blob(a, 520, 150, 560, 359)
    pts = np.array([[540, 250]], np.float32)
    out = primary_person(a, keep_points=pts, other_person_boxes=PASSER_BY_BOX, feather_px=0)
    assert out[250, 540] == 1.0


def test_other_person_boxes_filters_user_small_weak_and_hand_boxes():
    a = scene()
    boxes = np.array([
        [190, 40, 410, 359],    # the user
        [510, 140, 570, 359],   # a real passer-by
        [90, 330, 150, 359],    # cropped hand detected as a small weak "person"
        [20, 100, 90, 350],     # tall box, but contains the user's hand
    ], np.float32)
    names = ["person"] * 4
    conf = np.array([0.95, 0.9, 0.49, 0.9])
    hand = np.array([[50, 200]], np.float32)
    out = other_person_boxes(boxes, names, conf, a, hand_points=hand)
    assert out.tolist() == [[510, 140, 570, 359]]


# --- UserGate: keep only what RF-DETR sees as the user -------------------------------------

from smartblur.person import UserGate  # noqa: E402

SHAPE = (360, 640)


class _Dets:
    """The two fields UserGate reads from sv.Detections."""

    def __init__(self, masks, conf):
        self.mask, self.confidence = masks, np.array(conf, np.float32)

    def __len__(self):
        return len(self.mask)


def people(*items):
    """items: (x1, y1, x2, y2, confidence) rectangles as instance masks."""
    masks = np.zeros((len(items),) + SHAPE, bool)
    for m, (x1, y1, x2, y2, _) in zip(masks, items):
        m[y1:y2, x1:x2] = True
    return _Dets(masks, [c for *_, c in items])


USER = (200, 50, 400, 360, 0.95)
JACKET = (60, 120, 140, 360, 0.3)   # weak "person" that touches no hand


def gate_for(dets, hands=(), key=1, gate=None, dt=1 / 30):
    gate = gate or UserGate(dilate_px=4, hand_pad_px=6, feather_px=0)
    return gate, gate.update(dets, key, list(hands), SHAPE, dt)


def test_gate_keeps_user_and_drops_lookalike():
    _, g = gate_for(people(USER, JACKET))
    assert g[200, 300] == 1.0 and g[200, 100] == 0.0


def test_gate_keeps_weak_person_piece_that_touches_a_hand():
    arm = (450, 100, 520, 300, 0.27)        # raised arm returned as its own weak instance
    hand = np.array([[480, 120], [500, 130], [490, 150]], np.float32)
    _, g = gate_for(people(USER, arm, JACKET), hands=[hand])
    assert g[250, 485] == 1.0 and g[200, 100] == 0.0


def test_gate_keeps_hands_the_person_mask_missed():
    hand = np.array([[560, 40], [600, 40], [580, 80]], np.float32)
    _, g = gate_for(people(USER), hands=[hand])
    assert g[55, 580] == 1.0


def test_gate_is_off_until_the_detector_reports():
    gate = UserGate()
    assert gate.update(None, None, [], SHAPE, 1 / 30) is None


def test_gate_holds_through_a_brief_miss_then_blurs_everything():
    gate, _ = gate_for(people(USER), key=1)
    _, g = gate_for(people(JACKET), key=2, gate=gate, dt=0.3)     # user missed once
    assert g[200, 300] == 1.0
    _, g = gate_for(people(JACKET), key=3, gate=gate, dt=1.0)     # user gone
    assert not g.any()
