# stream-timing

Boundary accuracy of the Stage-3 stream tracker on a continuous stream with human start times: song recall and precision, splits (one song cut into several), false positives per hour, and start-time error (MAE, median, signed bias, share within 3 / 5 / 10 s). End-time error and segment IoU are added when the ground truth has end times.

Headline (60 min singing stream, 11 songs, 627-song DB, v0.4.0): recall 11 / 11, precision 100%, 0 splits, 0.00 FP/hr, start MAE 5.51 s, median 4.00 s, bias +2.75 s against human comment timestamps. Details in `docs/experiments.md` section 5 (M6).

```bash
uv run python benchmarks/stream-timing/run.py \
    --pred data/tuning_cache/<ID>/timeline.json \
    --gt-jsonl data/vod_timelines.jsonl \
    --video-id <ID> --slice-start-s 9207 --slice-end-s 12807
```

`--pred` is a raw timeline written by `scripts/build_demo_timelines_fast.py` (or cached by the tuner under `data/tuning_cache/<ID>/`). The ground truth `data/vod_timelines.jsonl` and the VOD audio are local only and not committed, so this benchmark cannot be rerun from a clean checkout. The tracker's end-to-end release numbers are scored by `live-sing-range` instead.
