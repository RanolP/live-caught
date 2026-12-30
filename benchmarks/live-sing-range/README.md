# live-sing-range

LiveSingRangeEval: full stream VODs scored against hand-labelled time ranges (a song id, `Unknown Song` or `Not Singing`). The definition, metrics and ground-truth workflow are in [`docs/live-sing-range-eval.md`](../../docs/live-sing-range-eval.md). The scorers stay in `scripts/` because the release pipeline imports them.

| What | Script | Command |
|---|---|---|
| Site score table (the recordings of `configs/lsreval.json`, version columns) | `scripts/score_site_eval.py` | `uv run python scripts/score_site_eval.py` |
| Three-axis scorer over a split | `scripts/eval_live_sing_range.py` | `uv run python scripts/eval_live_sing_range.py --split dev --db artifacts/release/<db>.lcvdb.npz` |

- Ground truth: `eval/live_sing_range/<video_id>.json`, one file per VOD (20 files, 19 VODs plus `dev_candidates.json`, the VOD-to-performance candidates). Test is scored once with thresholds fixed on dev.
- Model timelines for `eval_live_sing_range.py` go in `data/eval_timelines/<video_id>.json`, written by `scripts/build_demo_timelines_fast.py --singing --emit-live`. `score_site_eval.py` reads `eval/releases/<version>.json`.
- VOD audio is local only and never committed, so the scores cannot be reproduced from a clean checkout.
- Baselines scored with the same rows: [`../same-db-baselines`](../same-db-baselines/README.md).
