"""Scores every release on the recordings of LiveSingRangeEval (configs/lsreval.json).

  uv run python scripts/score_site_eval.py

Row definitions are in docs/live-sing-range-eval.md, "Site score table". Every row is the mean over the recordings.
eval/releases/<version>.json holds what a release printed for each recording: its final ranges and the places it showed.
"""
from __future__ import annotations

import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught import range_eval as R  # noqa: E402

DATASET = ROOT / "configs/lsreval.json"
LABELS = ROOT / "eval/live_sing_range"
POSITION_TRUTH = ROOT / "eval/song_positions.json"
RELEASES = ROOT / "eval/releases"
TRUST = ("right", "db_found", "unk_marked", "no_misid", "no_false")
POSITIONS = ("bscore", "one_piece")  # `position` is scored but left out of Overall
TOL_S = 1.0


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


def shown(v):
    return f"{v * 100:.1f}"


def position_share(takes, positions, hand, tol=TOL_S):
    """Of the seconds a hand song's name is shown inside its range, the share whose shown zero is within `tol` of the
    zero of the recording it is given for (eval/song_positions.json).  No position yet, or one in a recording the
    stream does not match, is wrong.  Time outside every take has no known place and is not counted."""
    good = named = 0.0
    for a, b in zip(positions, [*positions[1:], {"t": hand[-1].end}]):
        for h in hand:
            if a["s"] != h.label:
                continue
            for take in takes:
                lo, hi = max(a["t"], h.start, take["start"]), min(b["t"], h.end, take["end"])
                if hi <= lo:
                    continue
                zero = take["zeros"].get(a["src"])
                named += hi - lo
                good += (hi - lo) * (zero is not None and a["zero"] is not None and abs(a["zero"] - zero) <= tol)
    return good / named if named else 0.0


def load_hand(vid: str, merges: dict[str, str] | None = None) -> tuple[list[R.Range], float]:
    gt = R.load_gt(LABELS / f"{vid}.json")
    return [R.Range(r["start"], r["end"], (merges or {}).get(r["label"], r["label"])) for r in gt["ranges"]], float(gt["duration_s"])


def score_release(version: str, outputs: dict[str, dict], merges: dict[str, str] | None = None) -> dict[str, float]:
    """`outputs` is {video id: {"ranges", "positions"}}; `merges` maps merged work ids of the labels to the kept ones."""
    takes = json.loads(POSITION_TRUTH.read_text(encoding="utf-8"))
    per = []
    for vid in json.loads(DATASET.read_text(encoding="utf-8"))["recordings"]:
        hand, dur = load_hand(vid, merges)
        r = rows(hand, ranges(outputs[vid]["ranges"]), dur)
        r["position"] = position_share(takes[vid], outputs[vid]["positions"], hand)
        print(version, vid, {k: shown(v) for k, v in r.items()})
        per.append(r)
    clamp = lambda v: max(-1.0, min(1.0, v))  # noqa: E731
    mu = {k: float(np.mean([r[k] for r in per])) for k in per[0]}
    overall = np.mean([clamp(mu[k]) for k in TRUST]) / 2 + np.mean([clamp(mu[k]) for k in POSITIONS]) / 2
    print("MEAN", version, "overall", shown(overall), {k: shown(v) for k, v in mu.items()})
    return {"overall": float(overall), **mu}


def main():
    for path in sorted(RELEASES.glob("*.json")):
        score_release(path.stem, json.loads(path.read_text(encoding="utf-8")))


if __name__ == "__main__":
    main()
