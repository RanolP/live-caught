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

SITE_CONFIG = ROOT / "configs/site_timelines.json"
POSITION_TRUTH = ROOT / "eval/song_positions.json"
RELEASE_POSITIONS = ROOT / "eval/release_positions.json"  # older weights and DBs under the current position rule
TRUST = ("right", "db_found", "unk_marked", "no_misid", "no_false")
POSITIONS = ("bscore", "one_piece")  # `position` is scored but left out of Overall, which older versions must share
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
    return "N/A" if v is None else f"{v * 100:.1f}"


def position_share(takes, positions, hand, tol=TOL_S):
    """Of the seconds a hand song's name is shown inside its range, the share whose shown zero is within `tol` of the
    zero of the recording it is given for (eval/song_positions.json).  No position yet, or one in a recording the
    stream does not match, is wrong."""
    good = named = 0.0
    for a, b in zip(positions, [*positions[1:], {"t": hand[-1].end}]):
        for h in hand:
            if a["s"] != h.label or (s := overlap(h, R.Range(a["t"], b["t"], h.label))) <= 0:
                continue
            take = next(x for x in takes if x["start"] < h.end and x["end"] > h.start)
            zero = take["zeros"].get(a["src"])
            named += s
            good += s * (zero is not None and a["zero"] is not None and abs(a["zero"] - zero) <= tol)
    return good / named if named else 0.0


def score_site(timelines: Path, baseline: Path, recordings: dict[str, str]) -> dict[str, dict[str, float | None]]:
    per = {}
    takes = json.loads(POSITION_TRUTH.read_text(encoding="utf-8"))
    older = json.loads(RELEASE_POSITIONS.read_text(encoding="utf-8"))
    old = {version: [] for version in older}
    for name, vid in recordings.items():
        d = json.loads((timelines / f"{vid}.json").read_text(encoding="utf-8"))
        dur = float(d["duration_s"])
        hand = ranges(d["hand"])
        base = json.loads((baseline / vid / "timeline.json").read_text(encoding="utf-8"))
        for model, pred, positions in (("v0.5.0", R.final_timeline(base, dur), older["v0.5.0"][vid]), ("trunk", ranges(d["ranges"]), d.get("positions"))):
            r = rows(hand, pred, dur)
            r["position"] = None if positions is None else position_share(takes[vid], positions, hand)
            print(name, vid, model, {k: shown(v) for k, v in r.items()})
            per.setdefault(model, []).append(r)
        for version, positions in older.items():
            old[version].append(position_share(takes[vid], positions[vid], hand))
    clamp = lambda v: max(-1.0, min(1.0, v))  # noqa: E731
    means = {}
    for model, rs in per.items():
        mu = {k: None if any(r[k] is None for r in rs) else float(np.mean([r[k] for r in rs])) for k in rs[0]}
        overall = np.mean([clamp(mu[k]) for k in TRUST]) / 2 + np.mean([clamp(mu[k]) for k in POSITIONS]) / 2
        print("MEAN", model, "overall", f"{overall * 100:.1f}", {k: shown(v) for k, v in mu.items()})
        means[model] = {"overall": float(overall), **mu}
    for version, shares in old.items():
        print("Position Detection", version, shown(float(np.mean(shares))))
    return means


def main():
    config = json.loads(SITE_CONFIG.read_text(encoding="utf-8"))
    score_site(ROOT / "web/public/timelines", ROOT / config["baseline"], config["recordings"])


if __name__ == "__main__":
    main()
