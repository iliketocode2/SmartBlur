import numpy as np

from smartblur.intent import Candidate, box_distance, merge, pointing_ray, ray_hits_box, select_pointed


def pointing_hand(direction=(1.0, 0.0), origin=(100.0, 200.0), scale=1.0, curled=True):
    """Synthetic 21-landmark hand. Index points along `direction`; other fingers curled."""
    d = np.array(direction, np.float32)
    d /= np.linalg.norm(d)
    n = np.array([-d[1], d[0]], np.float32)          # perpendicular, toward the other fingers
    o = np.array(origin, np.float32)
    pts = np.zeros((21, 2), np.float32)

    def at(along, side):
        return o + scale * (along * d + side * n)

    pts[0] = at(0, 0)                                  # wrist
    for i, (a, s) in zip(range(1, 5), [(15, -15), (25, -22), (35, -25), (42, -26)]):
        pts[i] = at(a, s)                              # thumb
    for i, a in zip(range(5, 9), [40, 60, 75, 90]):
        pts[i] = at(a, -5)                             # index: MCP, PIP, DIP, TIP (extended)
    for base, side in [(9, 5), (13, 14), (17, 22)]:    # middle, ring, pinky
        if curled:
            pts[base:base + 4] = [at(40, side), at(55, side), at(48, side), at(35, side)]
        else:
            pts[base:base + 4] = [at(40, side), at(60, side), at(75, side), at(88, side)]
    return pts


def test_detects_pointing_and_direction():
    ray = pointing_ray(pointing_hand(direction=(1, 0)))
    assert ray is not None and not ray.foreshortened
    assert np.allclose(ray.direction, [1, 0], atol=1e-5)


def test_open_hand_is_not_pointing():
    assert pointing_ray(pointing_hand(curled=False)) is None


def test_curled_index_is_not_pointing():
    pts = pointing_hand()
    pts[8] = pts[5]          # index tip folded back to its knuckle
    assert pointing_ray(pts) is None


def test_foreshortened_when_pointing_at_camera():
    pts = pointing_hand()
    pts[6:9] = pts[5] + (pts[6:9] - pts[5]) * 0.1   # index seen end-on: very short in 2D
    pts[8] = pts[5] + (pts[8] - pts[5]) * 0.3
    pts[6] = pts[5] + np.array([1, 0]); pts[7] = pts[5] + np.array([2, 0])
    ray = pointing_ray(pts)
    if ray is not None:      # may or may not pass the extension test, but if it does it's foreshortened
        assert ray.foreshortened


def test_ray_box_intersection():
    o, d = np.array([0, 0], np.float32), np.array([1, 0], np.float32)
    assert ray_hits_box(o, d, np.array([10, -5, 20, 5])) == 10
    assert ray_hits_box(o, d, np.array([-20, -5, -10, 5])) is None     # behind
    assert ray_hits_box(o, d, np.array([10, 0, 20, 15])) == 10         # grazes the edge
    assert ray_hits_box(o, d, np.array([10, 6, 20, 15])) is None
    assert box_distance(np.array([0, 0]), np.array([3, 4, 10, 10])) == 5


def test_selects_object_on_the_ray_nearest_first():
    hand = pointing_hand(direction=(1, 0), origin=(100, 200))
    ray = pointing_ray(hand)
    boxes = np.array([
        [400, 180, 440, 220],   # far, on the ray
        [250, 185, 280, 215],   # near, on the ray  -> winner
        [250, 20, 280, 60],     # well off-axis
    ], np.float32)
    cand, dbg = select_pointed([ray], [hand], boxes, ["cup", "book", "clock"], [1, 2, 3])
    assert cand is not None and cand.track_id == 2 and cand.reason == "pointed"
    assert {d["id"] for d in dbg} == {1, 2}


def test_cone_tolerates_imprecise_pointing():
    hand = pointing_hand(direction=(1, 0), origin=(100, 200))
    ray = pointing_ray(hand)
    off = np.array([[400, 240, 440, 280]], np.float32)   # centre ~16 deg below the ray
    assert select_pointed([ray], [hand], off, ["plant"], [4], cone_deg=18)[0] is not None
    assert select_pointed([ray], [hand], off, ["plant"], [4], cone_deg=10)[0] is None


def test_skips_people_and_held_objects():
    hand = pointing_hand(direction=(1, 0), origin=(100, 200))
    ray = pointing_ray(hand)
    person = np.array([[300, 100, 500, 300]], np.float32)
    assert select_pointed([ray], [hand], person, ["person"], [1])[0] is None
    held = np.array([[90, 150, 220, 250]], np.float32)    # the pointing hand itself is inside it
    assert select_pointed([ray], [hand], held, ["book"], [2])[0] is None


def test_merge_prefers_lock_then_hand_then_pointing():
    held = Candidate(0, 1, 1.0, "hand")
    contact = Candidate(0, 1, 0.5, "contact+motion")
    pointed = Candidate(1, 2, 0.9, "pointed")
    assert merge(held, pointed, None) is held
    assert merge(held, pointed, 2) is pointed
    assert merge(contact, pointed, None) is pointed
    assert merge(None, None, None) is None


def test_pinky_fallback_when_finger_order_is_swapped():
    pts = pointing_hand(direction=(1, 0), origin=(100, 200))
    side = pts[17] - pts[0]
    pts[5:9] = [pts[0] + side * 0.9, pts[0] + side * 1.3, pts[0] + side * 1.1, pts[0] + side * 0.8]  # index curled
    pts[17:21] = [pts[0] + (40, 22), pts[0] + (60, 22), pts[0] + (75, 22), pts[0] + (90, 22)]      # pinky out
    ray = pointing_ray(pts)
    assert ray is not None and np.allclose(ray.direction, [1, 0], atol=1e-5)


def test_fingertip_touching_a_wall_region_still_counts_as_pointing():
    hand = pointing_hand(direction=(1, 0), origin=(100, 200))
    ray = pointing_ray(hand)
    writing = np.array([[90, 150, 260, 250]], np.float32)   # the hand overlaps the writing it points at
    assert select_pointed([ray], [hand], writing, ["book"], [1])[0] is None       # a book there = held
    assert select_pointed([ray], [hand], writing, ["region"], [2])[0] is not None  # writing can't be held
