"""Write the public page's recordings (web/public/timelines/) from build_demo_timelines_fast.py --viterbi output.

Keeps what the page draws: the final ranges and the per-step candidates, plus `positions` (where in which recording, scored only), `hand` (the labels, with `name` for a song outside the DB) and `score` (share
of seconds where state and song are both right, for this timeline and for --baseline).  The page shows only recordings
whose labels a person has fully reviewed, so any other recording is refused.  `index.json` lists every recording's
`score.now`.
"""

from __future__ import annotations

import argparse
import json
from collections.abc import Collection, Iterable
from pathlib import Path

from live_caught import range_eval as R

ROOT = Path(__file__).resolve().parents[1]
OUT = ROOT / "web/public/timelines"


def right_share(gt: list[R.Range], pred: list[R.Range], dur: float) -> float:
    cells = R.confusion(gt, pred, dur)["cells"]
    return round(float(sum(cells[k, k] for k in R.CLASSES) / dur), 4)


def work_ids(path: Path) -> set[str]:
    return {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}


def export_timelines(
    video_ids: Iterable[str], timelines: Path, baseline: Path, works: Path,
    merges: dict[str, str], shown: Collection[str], out_dir: Path, *, model_label: str | None = None,
) -> None:
    in_db = work_ids(works)
    as_json = lambda rs: [{"start_s": round(r.start, 1), "end_s": round(r.end, 1), "label": r.label} for r in rs]
    for vid in video_ids:
        tl = json.loads((timelines / f"{vid}.json").read_text(encoding="utf-8"))
        out = {k: tl[k] for k in ("video_id", "title", "duration_s", "model", "hop_s", "ranges")}
        if "positions" in tl:
            out["positions"] = tl["positions"]
        if model_label is not None:
            out["model"] = model_label
        out["steps"] = [{"c": s["c"], "k": s["k"]} for s in tl["steps"]]
        gt = R.load_gt(ROOT / "eval/live_sing_range" / f"{vid}.json")
        if not gt["ranges"] or not all(r.get("reviewed") for r in gt["ranges"]):
            raise SystemExit(f"{vid}: its labels are not fully reviewed")
        for r in gt["ranges"]:
            r["label"] = merges.get(r["label"], r["label"])
        dur = float(gt["duration_s"])
        setlist = {e["index"]: e for e in gt.get("setlist", [])}
        named = {round(r["start"], 1): " - ".join(x for x in (setlist[i]["title"], setlist[i]["artist"]) if x)
                 for r in gt["ranges"] if (i := r.get("setlist_index")) is not None and i in setlist}
        hand = R.fill_gaps(R.gt_ranges(gt, in_db), dur)
        ours = [R.Range(r["start_s"], r["end_s"], r["label"]) for r in tl["ranges"]]
        base = json.loads((baseline / vid / "timeline.json").read_text(encoding="utf-8"))
        out["hand"] = as_json(hand)
        for r in out["hand"]:  # songs outside the DB are scored as Unknown Song, but the labeller knew them
            if r["label"] == R.UNKNOWN and r["start_s"] in named:
                r["name"] = named[r["start_s"]]
        out["score"] = {"now": right_share(hand, ours, dur), "before": right_share(hand, R.final_timeline(base, dur), dur)}
        ids = {r["label"] for r in out["ranges"] + out["hand"]} | {k["s"] for s in out["steps"] for k in s["k"]}
        lost = ids.difference(shown, (R.UNKNOWN, R.NOT_SINGING))
        if lost:
            raise SystemExit(f"{vid}: songs missing from web/public/works.json: {sorted(lost)}")
        p = out_dir / f"{vid}.json"
        p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
        print(p.name, f"{p.stat().st_size / 1e6:.2f} MB", len(out["ranges"]), "ranges", out["score"])
    # The recording picker shows every recording's score before its timeline is loaded.
    scores = {q.stem: json.loads(q.read_text(encoding="utf-8"))["score"]["now"] for q in sorted(out_dir.glob("*.json")) if q.name != "index.json"}
    (out_dir / "index.json").write_text(json.dumps(scores) + "\n", encoding="utf-8")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("video_ids", nargs="+")
    ap.add_argument("--timelines", type=Path, required=True, help="directory of <video_id>.json with `ranges`")
    ap.add_argument("--baseline", type=Path, required=True, help="tuning cache whose <video_id>/timeline.json is compared")
    ap.add_argument("--works", type=Path, required=True, help="works of the DB both timelines were made with")
    ap.add_argument("--merges", type=Path, help="JSON {merged work id: kept work id} for that DB")
    a = ap.parse_args()
    merges = json.loads(a.merges.read_text(encoding="utf-8")) if a.merges else {}
    shown = json.loads((ROOT / "web/public/works.json").read_text(encoding="utf-8"))
    export_timelines(a.video_ids, a.timelines, a.baseline, a.works, merges, shown, OUT)


if __name__ == "__main__":
    main()
