"""LiveSingRangeEval scorer (docs/live-sing-range-eval.md): three axes over VODs with ground-truth ranges.

  eval_live_sing_range.py --split dev --db artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz
  eval_live_sing_range.py --split dev --self-check          # GT scored against a synthetic perfect timeline
  eval_live_sing_range.py --split dev --use proposed       # score against the model-proposed times instead

GT files: eval/live_sing_range/<video_id>.json.  Model timelines: <timelines>/<video_id>.json written by
scripts/build_demo_timelines_fast.py --singing --emit-live (segments = final timeline, steps[].p, live, cost).
Test is scored once with thresholds fixed on dev; this script never tunes anything.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught import range_eval as R  # noqa: E402

SHORT = {"song": "song_id", R.UNKNOWN: "Unknown", R.NOT_SINGING: "NotSing"}


def fmt_conf(c: dict, unit: str, nd: int) -> str:
    cells, wrong = c["cells"], c["wrong_id"]
    f = (lambda x: f"{x:{nd+8}.{nd}f}") if nd else (lambda x: f"{int(x):9d}")
    hdr = "true \\ pred".ljust(14) + "".join(SHORT[b].rjust(10 + nd) for b in R.CLASSES) + "   (+wrong_id)"
    lines = [f"  3x3 confusion in {unit} (row = truth)", "  " + hdr]
    for a in R.CLASSES:
        row = "  " + SHORT[a].ljust(14) + "".join(f(cells[(a, b)]).rjust(10 + nd) for b in R.CLASSES)
        row += f"   {f(wrong).strip()}" if a == "song" else ""
        lines.append(row)
    s_row = sum(cells[("song", b)] for b in R.CLASSES) + wrong
    nots = sum(cells[(a, "song")] for a in (R.UNKNOWN, R.NOT_SINGING))
    pred_song = sum(cells[(a, "song")] for a in R.CLASSES) + wrong
    t1 = nots / pred_song if pred_song else 0.0
    t2 = (cells[("song", R.UNKNOWN)] + cells[("song", R.NOT_SINGING)]) / s_row if s_row else 0.0
    mis = wrong / s_row if s_row else 0.0
    lines.append(f"  type I  (song reported where truth is Unknown/NotSinging): {t1:.1%} of predicted-song {unit}")
    lines.append(f"  type II (sung song missed -> Unknown/NotSinging):          {t2:.1%} of true-song {unit}")
    lines.append(f"  misidentification (singing found, wrong song_id):           {mis:.1%} of true-song {unit}")
    return "\n".join(lines)


def pct(xs, q):
    return float(np.percentile(np.abs(xs), q)) if len(xs) else float("nan")


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--split", choices=["dev", "test"], required=True)
    ap.add_argument("--gt-dir", type=Path, default=ROOT / "eval" / "live_sing_range")
    ap.add_argument("--timelines", type=Path, default=ROOT / "data" / "eval_timelines")
    ap.add_argument("--db", type=Path, help="DB under test: GT songs absent from it are scored as Unknown Song")
    ap.add_argument("--use", choices=["confirmed", "proposed"], default="confirmed", help="which GT times to score against")
    ap.add_argument("--self-check", action="store_true", help="synthetic perfect timeline from the GT (sanity)")
    ap.add_argument("--min-state-s", type=float, default=10.0, help="fold Unknown/NotSinging pieces shorter than this (0 = raw)")
    ap.add_argument("--only-confirmed", action="store_true", help="skip GT files whose status is not confirmed")
    ap.add_argument("--json", type=Path, help="also write the numbers here")
    a = ap.parse_args()

    db_ids = None
    if a.db:
        z = np.load(a.db, allow_pickle=True)
        db_ids = {str(s) for s in z["song_ids"].tolist()}
    files = sorted(p for p in a.gt_dir.glob("*.json") if p.name != "dev_candidates.json")
    vods = []
    for p in files:
        gt = R.load_gt(p)
        if gt.get("split") != a.split or (a.only_confirmed and gt.get("status") != "confirmed"):
            continue
        vods.append(gt)
    if not vods:
        raise SystemExit(f"no GT files for split={a.split} in {a.gt_dir}")
    key = "proposed_" if a.use == "proposed" else ""
    print(f"LiveSingRangeEval split={a.split} gt={a.use} vods={len(vods)} db={'none' if db_ids is None else a.db.name} "
          f"self_check={a.self_check} min_state_s={a.min_state_s}")
    drafts = sum(1 for g in vods if g.get("status") != "confirmed")
    if drafts:
        print(f"  NOTE {drafts}/{len(vods)} GT files are unconfirmed drafts (proposed times); scores are not yet meaningful")

    tot_s, tot_r = R.empty_conf(0.0), R.empty_conf(0)
    errs_s, errs_e, pieces, flips, unmatched, nrng = [], [], [], [], 0, 0
    frac_bounds = []
    lats, lat_missed, cpu, rss, cpu_per_h, gpu = [], 0, [], [], [], []
    have_live, no_tl = 0, []
    per_vod = []
    for gt in vods:
        vid, dur = gt["video_id"], float(gt["duration_s"])
        g = R.fill_gaps(R.gt_ranges(gt, db_ids, key), dur)
        if a.self_check:
            tl = R.synth_timeline_from_gt(g, dur)
            pred = R.fill_gaps(R.merge_adjacent([R.Range(x.start, x.end, x.label) for x in g]), dur)
        else:
            tp = a.timelines / f"{vid}.json"
            if not tp.exists():
                no_tl.append(vid)
                continue
            tl = json.loads(tp.read_text(encoding="utf-8"))
            pred = R.final_timeline(tl, dur, a.min_state_s)
        for q in R.merge_adjacent(pred):
            if R.label_class(q.label) != R.NOT_SINGING:
                frac_bounds += [abs(q.start - round(q.start)) > 1e-6, abs(q.end - round(q.end)) > 1e-6]
        cs, cr = R.confusion(g, pred, dur), R.confusion_ranges(g, pred)
        tot_s, tot_r = R.add_conf(tot_s, cs), R.add_conf(tot_r, cr)
        b = R.boundary_stats(R.merge_adjacent(g), pred)  # back-to-back same-label true ranges are inseparable by label
        errs_s += b["start_err"]; errs_e += b["end_err"]; pieces += b["pieces"]; flips += b["flips"]
        unmatched += b["unmatched"]; nrng += b["n"]
        L = R.detection_latencies(g, tl.get("live"))
        if L is not None:
            have_live += 1
            lats += L["latency"]; lat_missed += L["missed"]
        c = tl.get("cost")
        if c:
            cpu.append(c["cpu_s"]); rss.append(c["peak_rss_mb"]); gpu.append(c.get("peak_gpu_mb"))
            cpu_per_h.append(c["cpu_s"] / (c["audio_s"] / 3600))
        per_vod.append(vid)
    if no_tl:
        print(f"  missing model timelines (skipped): {no_tl}")
    print(f"  scored VODs: {len(per_vod)}")

    print("\n[1] Trustness")
    print(fmt_conf(tot_s, "seconds", 1))
    print(fmt_conf(tot_r, "ranges", 0))
    print("  range rule: a true range is assigned the predicted label covering most of its time")

    print("\n[2] Range Robustness (final timeline; singing ranges = song_id + Unknown, matched by label)")
    allerr = errs_s + errs_e
    print(f"  true singing ranges {nrng}, with no same-label predicted piece: {unmatched}")
    if allerr:
        print(f"  |boundary error| n={len(allerr)} (starts {len(errs_s)}, ends {len(errs_e)}): "
              f"median {pct(allerr,50):.1f}s  p90 {pct(allerr,90):.1f}s  max {max(np.abs(allerr)):.1f}s")
        print(f"  share < 1 s: {R.subsecond_share(allerr):.1%}  (starts {R.subsecond_share(errs_s):.1%}, ends {R.subsecond_share(errs_e):.1%});"
              f" signed median start {np.median(errs_s):+.1f}s end {np.median(errs_e):+.1f}s")
        fr = np.array(frac_bounds)
        print(f"  predicted singing-piece boundaries off the whole-second grid: {np.mean(fr):.1%} of {len(fr)} "
              f"(hop_s = 2.0 s quantizes the p-state boundaries; only finalized song segments are refined)")
    if pieces:
        pc = np.array(pieces)
        print(f"  pieces per true range (same label): mean {pc.mean():.2f}, share ==1 {np.mean(pc==1):.1%}, share >1 {np.mean(pc>1):.1%}, max {pc.max()}")
        print(f"  label flips inside a true range: mean {np.mean(flips):.2f}, share with any flip {np.mean(np.array(flips)>0):.1%}")

    print("\n[3] Computation Efficiency")
    if cpu:
        mm = lambda xs: f"mean {np.mean(xs):.1f}  median {np.median(xs):.1f}"
        print(f"  CPU time s/VOD (whole process, GPU work excluded; n={len(cpu)}): {mm(cpu)};  per audio hour: {mm(cpu_per_h)}")
        print(f"  peak RSS MB (n={len(rss)}): {mm(rss)}   peak GPU MB: {mm([x for x in gpu if x])}")
    else:
        print("  CPU/memory: not recorded in these timelines (rebuild with scripts/build_demo_timelines_fast.py)")
    if have_live and (lats or lat_missed):
        l = np.array(lats)
        det = len(lats) / (len(lats) + lat_missed)
        print(f"  detection latency (live labels, {have_live} VODs): detected {len(lats)}/{len(lats)+lat_missed} true song ranges ({det:.1%})")
        if len(l):
            print(f"    seconds from true start: median {np.median(l):.1f}  mean {l.mean():.1f}  p90 {np.percentile(l,90):.1f}  share <= 5 s: {np.mean(l<=5):.1%} (target <= 5 s)")
    else:
        print("  detection latency: n/a (timelines carry no `live` labels; rebuild with --emit-live)")
    if a.use == "confirmed":
        bias = [(r["start"] - r["proposed_start"], r["end"] - r["proposed_end"]) for gt in vods for r in gt["ranges"] if r["label"] != R.NOT_SINGING]
        if bias:
            bb = np.array(bias)
            print(f"\n[bias] confirmed - proposed over {len(bb)} singing ranges: start mean {bb[:,0].mean():+.2f}s median {np.median(bb[:,0]):+.2f}s;"
                  f" end mean {bb[:,1].mean():+.2f}s median {np.median(bb[:,1]):+.2f}s; |delta|>=0.1 s on {np.mean(np.abs(bb).max(axis=1)>=0.1):.1%}")
    if a.json:
        a.json.write_text(json.dumps({"vods": per_vod, "seconds": {f"{k[0]}>{k[1]}": v for k, v in tot_s["cells"].items()} | {"song_wrong_id": tot_s["wrong_id"]},
                                      "ranges": {f"{k[0]}>{k[1]}": v for k, v in tot_r["cells"].items()} | {"song_wrong_id": tot_r["wrong_id"]}}, indent=1))


if __name__ == "__main__":
    main()
