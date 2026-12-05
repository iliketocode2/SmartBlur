"""Pure focus state machine with hysteresis.

IDLE -> CANDIDATE (same object seen with intent) -> LOCKED after `acquire` frames.
LOCKED holds through brief dropouts and releases after `release` frames without
evidence. A different object must also earn `acquire` frames to steal the lock.
"""

from __future__ import annotations

from dataclasses import dataclass
from enum import Enum


class State(str, Enum):
    IDLE = "IDLE"
    CANDIDATE = "CANDIDATE"
    LOCKED = "LOCKED"


@dataclass
class FocusSnapshot:
    state: State
    locked_id: int | None
    candidate_id: int | None
    progress: float      # 0..1 toward acquiring the current candidate
    changed: bool        # lock acquired, switched or released this update


class FocusStateMachine:
    def __init__(self, acquire: int = 5, release: int = 15) -> None:
        self.acquire = acquire
        self.release = release
        self.state = State.IDLE
        self.locked_id: int | None = None
        self.cand_id: int | None = None
        self.cand_count = 0
        self.miss = 0

    def _progress(self) -> float:
        return min(1.0, self.cand_count / self.acquire) if self.cand_id is not None else 0.0

    def update(self, evidence_id: int | None) -> FocusSnapshot:
        """`evidence_id`: track id of the object the user is showing this frame, or None."""
        prev_locked = self.locked_id

        # Accumulate evidence for a (new) candidate, decay it when absent.
        if evidence_id is not None and evidence_id != self.locked_id:
            if evidence_id == self.cand_id:
                self.cand_count += 1
            else:
                self.cand_id, self.cand_count = evidence_id, 1
        elif self.cand_id is not None and evidence_id != self.cand_id:
            self.cand_count -= 1
            if self.cand_count <= 0:
                self.cand_id, self.cand_count = None, 0

        # Promote a candidate that has earned it (acquire, or switch from another lock).
        if self.cand_id is not None and self.cand_count >= self.acquire:
            self.locked_id, self.miss = self.cand_id, 0
            self.cand_id, self.cand_count = None, 0

        # Hold or release the current lock.
        if self.locked_id is not None:
            if evidence_id == self.locked_id:
                self.miss = 0
            elif prev_locked == self.locked_id:   # no evidence for an existing lock
                self.miss += 1
                if self.miss >= self.release:
                    self.locked_id, self.miss = None, 0

        if self.locked_id is not None:
            self.state = State.LOCKED
        elif self.cand_id is not None:
            self.state = State.CANDIDATE
        else:
            self.state = State.IDLE
        return FocusSnapshot(self.state, self.locked_id, self.cand_id, self._progress(),
                             changed=self.locked_id != prev_locked)
