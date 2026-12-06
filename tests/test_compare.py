import numpy as np

from smartblur.compare import describe, side_by_side


def test_side_by_side_keeps_output_size_and_places_halves():
    left = np.full((720, 1280, 3), 50, np.uint8)
    right = np.full((720, 1280, 3), 200, np.uint8)
    out = side_by_side(left, right, "holding something up")
    assert out.shape == (720, 1280, 3)
    assert out[360, 320].tolist() == [50, 50, 50] and out[360, 960].tolist() == [200, 200, 200]


def test_captions_never_expose_class_names():
    assert describe("hand", "knife") == "holding something up"
    assert describe("pointed", "writing") == "pointing at writing"
    assert describe("pointed", "that") == "pointing at something"
    assert describe(None, None) == "person + whatever you show"
