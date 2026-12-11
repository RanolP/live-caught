"""Scores the site's eval table (web/index.html #eval): v0.5.0 vs trunk over the demo VODs A1 and A2.

  uv run python scripts/score_site_eval.py

Row definitions are in docs/live-sing-range-eval.md, "Site score table". Every row is the mean over the VODs.
v0.5.0 = final timeline of data/tuning_cache_db2_v050/<vid>/timeline.json; trunk = ranges in web/public/timelines/<vid>.json.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught import range_eval as R  # noqa: E402

VIDS = {"A1": "3TCowdo4WN4", "A2": "8Xlc9NOKjMY"}
TRUST = ("right", "db_found", "unk_marked", "no_misid", "no_false")
BOUNDARIES = ("bscore", "one_piece")


def ranges(xs):
    return [R.Range(x["start_s"], x["end_s"], x["label"]) for x in xs]


def overlap(a, b):
    return max(0.0, min(a.end, b.end) - max(a.start, b.start))


def false_alarm_s(hand, pred):
    """Seconds a DB song is named over hand time with no DB song.

    A predicted range that also overlaps the same song in the hand labels found that song; its excess is a
    boundary error and is left to bscore, so one overrun is not penalised twice.
    """
    t = 0.0
    for p in pred:
        if R.label_class(p.label) != "song":
            continue
        if any(h.label == p.label and overlap(p, h) > 0 for h in hand):
            continue
        t += sum(overlap(p, h) for h in hand if R.label_class(h.label) != "song")
    return t


def rows(hand, pred, dur):
    c = R.confusion(hand, pred, dur)
    cl = c["cells"]
    cr = R.confusion_ranges(hand, pred)["cells"]
    nsong = sum(1 for r in hand if R.label_class(r.label) == "song")
    nunk = sum(1 for r in hand if R.label_class(r.label) == R.UNKNOWN)
    song_s = sum(r.end - r.start for r in hand if R.label_class(r.label) == "song")
    b = R.boundary_stats(hand, pred)
    e = np.abs(np.array(b["start_err"] + b["end_err"]))
    return {
        "right": sum(cl[k, k] for k in R.CLASSES) / dur,
        "db_found": cr["song", "song"] / nsong,
        "unk_marked": cr[R.UNKNOWN, R.UNKNOWN] / nunk,
        "no_misid": 1 - c["wrong_id"] / 10,
        "no_false": 1 - 10 * false_alarm_s(hand, pred) / song_s,
        "bscore": float(np.maximum(-1, 1 - e / 2.5).mean()),
        "one_piece": sum(1 for p in b["pieces"] if p == 1) / b["n"],
    }


def main():
    per = {}
    for name, vid in VIDS.items():
        d = json.loads((ROOT / f"web/public/timelines/{vid}.json").read_text())
        dur = float(d["duration_s"])
        hand = ranges(d["hand"])
        base = json.loads((ROOT / f"data/tuning_cache_db2_v050/{vid}/timeline.json").read_text())
        for model, pred in (("v0.5.0", R.final_timeline(base, dur)), ("trunk", ranges(d["ranges"]))):
            r = rows(hand, pred, dur)
            print(name, vid, model, {k: f"{v * 100:.1f}" for k, v in r.items()})
            per.setdefault(model, []).append(r)
    clamp = lambda v: max(-1.0, min(1.0, v))  # noqa: E731
    for model, rs in per.items():
        mu = {k: float(np.mean([r[k] for r in rs])) for k in rs[0]}
        overall = np.mean([clamp(mu[k]) for k in TRUST]) / 2 + np.mean([clamp(mu[k]) for k in BOUNDARIES]) / 2
        print("MEAN", model, "overall", f"{overall * 100:.1f}", {k: f"{v * 100:.1f}" for k, v in mu.items()})


if __name__ == "__main__":
    main()
