import numpy as np

from smartblur.regions import REGION_ID_BASE, RegionTracker, box_mask, drop_overlapping, iou, propose


def test_iou_matrix():
    a = np.array([[0, 0, 10, 10]], np.float32)
    b = np.array([[0, 0, 10, 10], [5, 0, 15, 10], [20, 20, 30, 30]], np.float32)
    assert np.allclose(iou(a, b), [[1.0, 1 / 3, 0.0]])


def test_tracker_keeps_ids_and_tolerates_misses():
    t = RegionTracker(max_missed=2)
    first = t.update(np.array([[10, 10, 50, 50]], np.float32))
    tid = first[0].track_id
    assert tid >= REGION_ID_BASE
    assert t.update(np.zeros((0, 4), np.float32)) == []            # flicker: not visible this frame
    again = t.update(np.array([[12, 11, 52, 50]], np.float32))     # comes back slightly shifted
    assert again[0].track_id == tid
    for _ in range(3):
        t.update(np.zeros((0, 4), np.float32))
    assert t.get(tid) is None                                      # gone after max_missed


def test_propose_finds_a_sign_on_a_plain_wall_but_not_the_person():
    img = np.full((360, 640, 3), 200, np.uint8)
    img[100:160, 450:520] = 40                                     # dark sign on a light wall
    img[150:360, 200:350] = 90                                     # the person
    person = np.zeros((360, 640), np.float32)
    person[150:360, 200:350] = 1.0
    boxes = propose(img, person)
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert x1 <= 452 and x2 >= 518 and y1 <= 102 and y2 >= 158


def test_box_mask_and_detection_dedup():
    m = box_mask(np.array([10, 10, 20, 20]), (100, 100), pad=2)
    assert m[8, 8] and not m[7, 7]
    t = RegionTracker()
    regs = t.update(np.array([[10, 10, 50, 50], [100, 100, 140, 140]], np.float32))
    kept = drop_overlapping(regs, np.array([[12, 12, 48, 48]], np.float32))
    assert [r.box[0] for r in kept] == [100]


def test_group_text_merges_lines_and_ignores_the_person():
    from smartblur.text import group_text
    text = np.zeros((360, 640), bool)
    text[100:104, 400:500] = True          # line 1
    text[112:116, 400:480] = True          # line 2, close below -> same paragraph
    text[200:203, 250:300] = True          # "text" on the person's face
    person = np.zeros((360, 640), np.float32)
    person[150:360, 200:350] = 1.0
    boxes = group_text(text, person)
    assert len(boxes) == 1
    x1, y1, x2, y2 = boxes[0]
    assert x1 <= 400 and x2 >= 499 and y1 <= 100 and y2 >= 115
