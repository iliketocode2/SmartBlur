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
