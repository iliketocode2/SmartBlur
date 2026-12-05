from smartblur.focus import FocusStateMachine, State


def run(fsm: FocusStateMachine, evidence: list):
    return [fsm.update(e) for e in evidence]


def test_acquires_after_n_frames():
    fsm = FocusStateMachine(acquire=5, release=15)
    snaps = run(fsm, [1] * 4)
    assert snaps[-1].state == State.CANDIDATE and snaps[-1].locked_id is None
    snap = fsm.update(1)
    assert snap.state == State.LOCKED and snap.locked_id == 1 and snap.changed


def test_brief_flicker_does_not_acquire():
    fsm = FocusStateMachine(acquire=5, release=15)
    snaps = run(fsm, [1, 1, None, None, None, None])
    assert snaps[-1].state == State.IDLE


def test_lock_survives_short_dropouts_and_releases_after_n():
    fsm = FocusStateMachine(acquire=2, release=5)
    run(fsm, [1, 1])
    snaps = run(fsm, [None] * 4 + [1] + [None] * 4)
    assert all(s.locked_id == 1 for s in snaps)
    snap = fsm.update(None)
    assert snap.state == State.IDLE and snap.locked_id is None and snap.changed


def test_switching_objects_requires_full_acquire():
    fsm = FocusStateMachine(acquire=3, release=10)
    run(fsm, [1, 1, 1])
    snaps = run(fsm, [2, 2])
    assert snaps[-1].locked_id == 1 and snaps[-1].candidate_id == 2
    snap = fsm.update(2)
    assert snap.locked_id == 2 and snap.changed


def test_progress_reports_fraction():
    fsm = FocusStateMachine(acquire=4, release=10)
    assert fsm.update(9).progress == 0.25


def test_missing_object_releases_twice_as_fast():
    fsm = FocusStateMachine(acquire=1, release=10)
    fsm.update(1)
    snaps = [fsm.update(None, locked_visible=False) for _ in range(5)]
    assert snaps[-2].locked_id == 1 and snaps[-1].locked_id is None


def test_miss_weight_speeds_up_release():
    fsm = FocusStateMachine(acquire=1, release=8)
    fsm.update(1)
    snaps = [fsm.update(None, miss_weight=4) for _ in range(2)]
    assert snaps[0].locked_id == 1 and snaps[1].locked_id is None
