"""LiveSingRangeEval proposer: draft ground truth for one VOD from its SongStudio setlist + a model timeline.

The setlist (ordered songs, no timestamps) is fetched from api.songstudio.live; each song is mapped to a catalog
song_id (title/artist match as in scripts/import_songstudio.py, plus catalog/merges.jsonl) or to "Unknown Song".
The model only places start/end for each song in that order (live_caught.range_eval.propose_ranges); it does not
choose songs.  Output eval/live_sing_range/<video_id>.json with proposed_start/proposed_end == start/end until a
human edits them in web/ (/confirm/).  Nothing is written to catalog/.  No audio is stored.

  propose_live_sing_range.py --candidates eval/live_sing_range/dev_candidates.json   # every accepted dev pair
  propose_live_sing_range.py --video-id y6AVt4Q3aCg --slug 두간 --performance-id 15428 --split test
  propose_live_sing_range.py --video-id qeb-JSvRrsU --split test --from-model        # no setlist: labels from the model
"""
from __future__ import annotations

import argparse
import json
import sys
import urllib.parse
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
from live_caught.catalog import SongCatalog  # noqa: E402
from live_caught.range_eval import NOT_SINGING, UNKNOWN, Range, fill_gaps, final_timeline, propose_ranges  # noqa: E402
import import_songstudio as ss  # noqa: E402

OUT = ROOT / "eval" / "live_sing_range"
TL = ROOT / "data" / "eval_timelines"


def merges() -> dict[str, str]:
    m = {}
    p = ROOT / "catalog" / "merges.jsonl"
    for l in p.read_text(encoding="utf-8").splitlines():
        if l.strip():
            r = json.loads(l)
            m[r["from"]] = r["to"]
    return m


def fetch_setlist(slug: str, pid: int) -> dict:
    return ss.get(f"/artist-profiles/{urllib.parse.quote(slug)}/performances/{pid}")


def map_setlist(songs: list[dict], cat: SongCatalog) -> list[dict]:
    mg = merges()
    res = ss.match(songs, cat)
    by_key = {}
    for kind in ("matched", "unsure", "new"):
        for r in res[kind]:
            by_key.setdefault((r["ss"]["title"], r["ss"]["artist"]), (kind, r))
    out = []
    for i, s in enumerate(songs):
        kind, r = by_key.get((s["title"], s["artist"]), ("new", None))
        label, extra = UNKNOWN, {}
        if kind == "matched":
            label = mg.get(r["song_id"], r["song_id"])
        elif kind == "unsure":
            extra["candidates"] = [c[0] for c in r["cands"]]
        out.append({"index": i, "title": s["title"], "artist": s["artist"], "label": label, "match": kind, **extra})
    return out


def build(video_id: str, split: str, streamer: str, dur: float, setlist_items, perf: dict | None, tl: dict, note: str = "") -> dict:
    if setlist_items is not None:
        labels = [x["label"] for x in setlist_items]
        placed = propose_ranges(tl, labels, dur)
        ranges = []
        for pl in placed:
            it = setlist_items[pl["index"]]
            ranges.append(Range(pl["start"], pl["end"], it["label"]))
        meta = {pl["index"]: pl for pl in placed}
    else:  # no setlist: the model's own final timeline (songs + singing/not-singing states)
        ranges = [r for r in final_timeline(tl, dur) if r.label != NOT_SINGING]
        meta = {}
    rs = fill_gaps(sorted(ranges, key=lambda r: r.start), dur)
    out_ranges = []
    idx_by_key = {(round(p["start"], 1), round(p["end"], 1)): i for i, p in meta.items()}
    for r in rs:
        d = {"start": round(r.start, 1), "end": round(r.end, 1), "label": r.label,
             "proposed_start": round(r.start, 1), "proposed_end": round(r.end, 1)}
        k = idx_by_key.get((d["start"], d["end"]))
        if k is not None and r.label != NOT_SINGING:
            d["setlist_index"] = k
            d["support"] = meta[k]["support"]
        out_ranges.append(d)
    return {
        "format": "live_sing_range/1",
        "video_id": video_id,
        "split": split,
        "streamer": streamer,
        "duration_s": dur,
        "status": "draft",  # draft -> confirmed by a human in /confirm/
        "pairing": {"approved": False, "source": "songstudio", "performance_id": perf["id"] if perf else None,
                    "performed_at": perf["performedAt"] if perf else None, "note": note},
        "proposer": {"model": tl.get("model"), "method": "setlist-constrained left-right Viterbi over singing p + final segments"
                     if setlist_items is not None else "model final timeline (no setlist)"},
        "setlist": setlist_items,
        "ranges": out_ranges,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--candidates", type=Path)
    ap.add_argument("--video-id")
    ap.add_argument("--slug")
    ap.add_argument("--performance-id", type=int)
    ap.add_argument("--split", choices=["dev", "test"], default="dev")
    ap.add_argument("--from-model", action="store_true")
    ap.add_argument("--timelines", type=Path, default=TL)
    ap.add_argument("--out", type=Path, default=OUT)
    ap.add_argument("--force", action="store_true", help="overwrite an existing GT file (never overwrites status=confirmed)")
    a = ap.parse_args()
    cat = SongCatalog.load(ROOT / "catalog" / "works.jsonl")
    jobs = []
    if a.candidates:
        d = json.loads(a.candidates.read_text(encoding="utf-8"))
        for s in d["streamers"]:
            for p in s["pairs"]:
                if not p["ambiguous"] and p.get("performance_id"):
                    jobs.append((p["vod_id"], "dev", s["slug"], p["performance_id"], f"date match {p['performed_at']} vs VOD {p['vod_date']}"))
    else:
        jobs.append((a.video_id, a.split, a.slug or "", a.performance_id, "date match, see docs"))
    for vid, split, slug, pid, note in jobs:
        tp = a.timelines / f"{vid}.json"
        if not tp.exists():
            print(f"skip {vid}: no timeline {tp}")
            continue
        dst = a.out / f"{vid}.json"
        if dst.exists():
            old = json.loads(dst.read_text(encoding="utf-8"))
            if old.get("status") == "confirmed" or not a.force:
                print(f"keep {dst.name} (status={old.get('status')}); pass --force to redraft a draft")
                continue
        tl = json.loads(tp.read_text(encoding="utf-8"))
        dur = float(tl["cost"]["audio_s"]) if tl.get("cost") else float(tl["duration_s"])
        perf = items = None
        if not a.from_model and pid:
            perf = fetch_setlist(slug, pid)
            items = map_setlist(perf["songs"], cat)
        gt = build(vid, split, slug, dur, items, perf, tl, note)
        a.out.mkdir(parents=True, exist_ok=True)
        dst.write_text(json.dumps(gt, ensure_ascii=False, indent=1), encoding="utf-8")
        n_song = sum(1 for r in gt["ranges"] if r["label"] != NOT_SINGING)
        kinds = {}
        for it in items or []:
            kinds[it["match"]] = kinds.get(it["match"], 0) + 1
        print(f"wrote {dst.name}: {len(gt['ranges'])} ranges ({n_song} singing), setlist {len(items or [])} {kinds}")


if __name__ == "__main__":
    main()
