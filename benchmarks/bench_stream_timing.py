"""Streaming Boundary Timing Accuracy Benchmark.

Evaluates continuous live-stream song detection on first-class boundary metrics:
  - Song Recall & Precision
  - Split Count (1 GT song fragmented into 2+ segments)
  - False Positives per Hour (FP/hr)
  - Start-time MAE, Median AE, Signed Bias, and Within ±3s / ±5s / ±10s
  - Optional End-time MAE & Segment IoU (when GT end times are available)

--pred is the raw timeline JSON scripts/build_demo_timelines_fast.py writes to its --out directory (or
data/tuning_cache/<video_id>/timeline.json); the exported web/public/timelines/*.json carry no segments.
Segments carry song_id/start_s/end_s/confidence; titles come from the --works catalog.

Usage:
  uv run python benchmarks/bench_stream_timing.py \
      --pred data/tuning_cache/<ID>/timeline.json \
      --gt-jsonl data/vod_timelines.jsonl \
      --video-id <ID> --slice-start-s 9207 --slice-end-s 12807
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

from live_caught.catalog import SongCatalog
from live_caught.tracking import (
    GroundTruthSegment,
    SongSegment,
    evaluate_boundary_timing,
)


def load_gt_from_jsonl(
    path: Path,
    video_id: str,
    slice_start_s: float = 0.0,
    slice_end_s: float | None = None,
) -> list[GroundTruthSegment]:
    gt_by_time: dict[float, GroundTruthSegment] = {}
    for line in path.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        if row.get("video_id") != video_id:
            continue
        t = row.get("start_s")
        if t is None:
            continue
        t = float(t)
        if t < slice_start_s or (slice_end_s is not None and t > slice_end_s):
            continue
        rel_t = round(t - slice_start_s, 1)
        end_t = row.get("end_s")
        rel_end = round(float(end_t) - slice_start_s, 1) if end_t is not None else None
        gt_by_time.setdefault(
            rel_t,
            GroundTruthSegment(
                start_s=rel_t,
                end_s=rel_end,
                title=str(row.get("song_title") or row.get("title") or row.get("raw_line") or ""),
                song_id=row.get("song_id"),
            ),
        )
    return [gt_by_time[k] for k in sorted(gt_by_time)]


def load_pred_from_timeline(path: Path, cat: SongCatalog, key: str = "segments") -> tuple[list[SongSegment], float]:
    """Segments of a release timeline JSON as SongSegments; confidence stands in for score_mean."""
    data = json.loads(path.read_text(encoding="utf-8"))
    if key not in data:
        raise SystemExit(f"{path} has no '{key}' (an exported site timeline? pass the raw build output)")
    segs = [
        SongSegment(
            song_id=s["song_id"],
            title=cat.title_of(s["song_id"]),
            artist=cat.artist_of(s["song_id"]),
            start_s=float(s["start_s"]),
            end_s=float(s["end_s"]),
            duration_s=float(s["end_s"]) - float(s["start_s"]),
            peak_z_max=0.0,
            score_mean=float(s.get("confidence", 0.0)),
            semitone=0,
            hits=0,
        )
        for s in data[key]
    ]
    steps = data.get("steps") or []
    dur = float(data.get("duration_s") or 0) or (steps[-1]["t"] + float(data.get("hop_s", 2.0)) if steps else 0.0)
    return segs, dur


def main() -> None:
    ap = argparse.ArgumentParser(description="Evaluate streaming song boundary timing accuracy.")
    ap.add_argument("--pred", type=Path, required=True, help="Release timeline JSON (scripts/build_demo_timelines_fast.py)")
    ap.add_argument("--key", choices=("segments", "segments_refined"), default="segments", help="which segment list to score")
    ap.add_argument("--works", type=Path, default=Path("catalog/works.jsonl"),
                    help="catalog for segment titles")
    ap.add_argument("--gt-jsonl", type=Path, required=True, help="Ground-truth JSONL with video_id/start_s/song_title")
    ap.add_argument("--video-id", type=str, required=True, help="Video ID to filter in GT JSONL")
    ap.add_argument("--slice-start-s", type=float, default=0.0, help="Slice start offset in original VOD (seconds)")
    ap.add_argument("--slice-end-s", type=float, default=None, help="Slice end offset in original VOD (seconds)")
    args = ap.parse_args()

    gt = load_gt_from_jsonl(args.gt_jsonl, args.video_id, args.slice_start_s, args.slice_end_s)
    pred, dur_s = load_pred_from_timeline(args.pred, SongCatalog.load(args.works), args.key)
    m = evaluate_boundary_timing(gt, pred, stream_duration_s=dur_s)

    print(f"=== Streaming Boundary Timing Report ({dur_s/60:.1f} min) ===")
    print(
        f"  Songs Matched : {m.matched_count}/{m.gt_count} "
        f"(Recall {m.song_recall*100:.1f}%, Precision {m.song_precision*100:.1f}%)"
    )
    print(f"  Splits        : {m.split_count}")
    print(f"  False Positives: {m.fp_count} ({m.fp_per_hour:.2f} FP/hr)")
    print(
        f"  Start Timing  : MAE={m.start_mae_s:.2f}s | Median AE={m.start_median_ae_s:.2f}s | "
        f"Bias={m.start_bias_s:+.2f}s"
    )
    print(
        f"  Within Tol    : ±3s={m.within_3s_pct:.1f}% | ±5s={m.within_5s_pct:.1f}% | ±10s={m.within_10s_pct:.1f}%"
    )
    if m.end_mae_s is not None and m.mean_iou is not None:
        print(f"  End / Overlap : End MAE={m.end_mae_s:.2f}s | Mean IoU={m.mean_iou:.3f}")
    print("\nPer-song breakdown:")
    for row in m.per_song:
        gm, gs = divmod(int(round(row["gt_start_s"])), 60)
        if row["matched"]:
            pm, ps = divmod(int(round(row["pred_start_s"])), 60)
            em, es = divmod(int(round(row["pred_end_s"])), 60)
            print(
                f"  GT {gm:02d}:{gs:02d} | Pred {pm:02d}:{ps:02d}–{em:02d}:{es:02d} "
                f"({row['err_s']:+5.1f}s) | splits={row['splits']} | {row['pred_title']}"
            )
        else:
            print(f"  GT {gm:02d}:{gs:02d} | MISSED | {row['gt_title']}")


if __name__ == "__main__":
    main()
