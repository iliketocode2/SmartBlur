import numpy as np

from smartblur.matte import MatteComposer

DT = 1 / 20
SHAPE = (36, 64)


def person():
    a = np.zeros(SHAPE, np.float32)
    a[10:, 20:40] = 1.0
    return a


def obj():
    m = np.zeros(SHAPE, bool)
    m[2:8, 50:60] = True
    return m


def run(composer, frames, mask, locked=True):
    out = None
    for _ in range(frames):
        out = composer.update(person(), mask, locked, DT)
    return out


def composer():
    return MatteComposer(ema=0.6, dilate_px=0, fade_seconds=0.2, unseen_hold_s=0.3)


def test_locked_object_fades_in_and_stays_sharp_while_seen():
    c = composer()
    out = run(c, 10, obj())
    assert out[5, 55] == 1.0 and c.object_weight == 1.0


def test_short_detection_gap_keeps_object_sharp():
    c = composer()
    run(c, 10, obj())
    out = run(c, 5, None)                     # 0.25 s unseen < 0.3 s hold
    assert out[5, 55] == 1.0


def test_object_gone_while_lock_holds_fades_out_no_ghost():
    c = composer()
    run(c, 10, obj())
    out = run(c, 6 + 4, None)                 # 0.3 s hold, then 0.2 s fade
    assert c.object_weight == 0.0 and out[5, 55] == 0.0
    assert out[20, 30] == 1.0                 # the person is untouched


def test_object_reappearing_fades_back_in():
    c = composer()
    run(c, 10, obj())
    run(c, 12, None)
    out = run(c, 4, obj())
    assert c.object_weight == 1.0 and out[5, 55] == 1.0


def test_release_resets_for_the_next_lock():
    c = composer()
    run(c, 10, obj())
    run(c, 12, None)                          # ghost faded out while still locked
    run(c, 6, None, locked=False)             # lock released
    run(c, 1, obj())                          # new lock: starts visible
    assert c.vis == 1.0 and c.unseen == 0.0


def test_new_lock_never_draws_the_previous_objects_mask():
    c = composer()
    run(c, 10, obj())                                  # object A locked at its spot
    out = c.update(person(), None, True, DT, key=2)    # lock moves to B, no mask for B yet
    assert out[5, 55] == 0.0 and c.last_mask is None


# --- find_stand_in: the locked object under a new track id ----------------------------------

from smartblur.matte import find_stand_in  # noqa: E402


def masks(*boxes):
    out = np.zeros((len(boxes),) + SHAPE, bool)
    for m, (x1, y1, x2, y2) in zip(out, boxes):
        m[y1:y2, x1:x2] = True
    return out


def test_stand_in_is_the_overlapping_detection():
    last = masks((50, 2, 60, 8))[0]
    dets = masks((0, 0, 10, 10), (51, 2, 61, 8))       # far away, and the same spot shifted 1 px
    assert find_stand_in(last, dets, ["cup", "remote"]) == 1


def test_no_stand_in_when_nothing_overlaps_enough():
    last = masks((50, 2, 60, 8))[0]
    dets = masks((58, 2, 64, 8))                       # small overlap only
    assert find_stand_in(last, dets, ["cup"], min_iou=0.3) is None


def test_stand_in_skips_excluded_classes():
    last = masks((20, 10, 40, 36))[0]
    dets = masks((20, 10, 40, 36))
    assert find_stand_in(last, dets, ["person"], excluded=("person",)) is None


def test_stand_in_must_still_be_held():
    last = masks((50, 2, 60, 8))[0]
    dets = masks((50, 2, 60, 8))                       # same spot, but nothing is holding it
    assert find_stand_in(last, dets, ["book"], allowed=set()) is None
    assert find_stand_in(last, dets, ["book"], allowed={0}) == 0

