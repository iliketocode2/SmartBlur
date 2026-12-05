"""Score a SmartBlur per-frame log against hand labels for a recorded clip.

    python eval/score_clip.py eval/labels/held_test.json recordings/replay.jsonl [more.jsonl ...]

Frames are aligned by row index with the label file's `time_base` log (the live run that
recorded the clip), because a replay runs on a different clock. Reports, per log:
  recall     : share of "holding" frames where focus was LOCKED
  false lock : share of "not holding" frames where focus was LOCKED
  per-object : recall for each labelled interval
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent


def load(path: Path) -> list[dict]:
    with open(path, encoding="utf-8") as f:
        return [json.loads(line) for line in f]


def score(labels: dict, rows: list[dict], times: list[float]) -> dict:
    margin = labels["margin"]
    intervals = labels["holding"]
    pos = neg = tp = fp = 0
    per = {name: [0, 0] for *_, name in intervals}
    for row, t in zip(rows, times):
        near_edge = any(abs(t - a) < margin or abs(t - b) < margin for a, b, _ in intervals)
        if near_edge:
            continue
        locked = row["locked"] is not None
        hit = next((name for a, b, name in intervals if a <= t <= b), None)
        if hit:
            pos += 1
            tp += locked
            per[hit][0] += locked
            per[hit][1] += 1
        else:
            neg += 1
            fp += locked
    return {"recall": tp / max(pos, 1), "false_lock": fp / max(neg, 1), "pos": pos, "neg": neg,
            "per_object": {k: v[0] / max(v[1], 1) for k, v in per.items()}}


def main() -> None:
    labels = json.loads(Path(sys.argv[1]).read_text())
    times = [r["t"] for r in load(ROOT / labels["time_base"])]
    for log_path in sys.argv[2:]:
        rows = load(Path(log_path))
        n = min(len(rows), len(times))
        s = score(labels, rows[:n], times[:n])
        objs = "  ".join(f"{k.split(' (')[0]} {v:.0%}" for k, v in s["per_object"].items())
        print(f"{Path(log_path).name:28s} recall {s['recall']:5.1%}  false-lock {s['false_lock']:5.1%}  "
              f"({s['pos']} pos / {s['neg']} neg)  | {objs}")


if __name__ == "__main__":
    main()
