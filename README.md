# live-caught

Lightweight, CPU-first model for detecting songs (`null | RealEntry`) from short, degraded live singing audio clips (live vocals over karaoke MR, ±6 semitone key shifts, multi-speaker SYNCROOM collabs, stream compression & chatter) — with a scalable **external UUIDv4 INT8 vector DB**. Training and DB use only official Originals, Karaoke MRs and CC-BY 4.0 LibriSpeech.

## Architecture at a Glance

- **Core Model (`CQT-ResNet-P`, `1.33M` params, `1.31 MB` INT8 ONNX)**:
  - Input: `16 kHz` mono PCM → fast STFT + sparse `144`-bin log-CQT (`2 bins/semitone`, `25 fps`, `8.0s` = `200` frames; `< 1.5 ms` CPU).
  - Pitch-shift equivariant 2D ResNet + `FreqGeMPool` + `AttentiveStatsPool` → `128-d` L2-normalized embedding.
  - **1-Thread CPU ONNX INT8 latency**: **`9.51 ms`** per `8.0s` shingle (`< 1%` of 1 CPU core @ 1 Hz).
- **External Multi-Arrangement Vector DB (`ExternalVectorDB`)**:
  - Keyed by self-managed canonical **UUIDv4 `song_id`** ([`catalog/works.jsonl`](./catalog/works.jsonl)); external IDs (SongStudio, MusicBrainz, VocaDB, TJ/KY) are aliases only.
  - Stores multiple reference arrangements (`Original/MV`, `TJ/KY Karaoke MR`) under the same UUIDv4.
  - Adding a new song requires **zero retraining**—just embed its reference audio and append `(uuidv4, vectors)`.
- **Progressive Long-Context Matching (`8s → 16s → 24s`)**:
  - Fast lock at `8s` when confidence + margin is high; accumulates slope-1 diagonal votes across `2s`-hop shingles up to `16–24s` (zero extra model passes) to catch signature guitar riffs, top notes, and chorus hooks.
- **External Pipeline Boundary**: Singing/speech VAD/AED gating (e.g., FireRedVAD AED) and browser/overlay UI live outside this model (consumed by `chan-necessity`, Apache-2.0).

## Benchmark Summary (`v0.6.0`)

[LiveSingRangeEval](./docs/live-sing-range-eval.md) runs each model over a full, uncut stream as it would live and compares its timeline with hand labels on a 0.1 s grid. Scores are the mean over the two `dev` VODs A1 `3TCowdo4WN4` and A2 `8Xlc9NOKjMY`; `scripts/score_site_eval.py` computes them and the row definitions are in that doc.

| Row | `v0.5.0` | **`v0.6.0`** |
|---|---:|---:|
| Overall | 57.5% | **69.3%** |
| Time labelled correctly | 87.4% | **95.2%** |
| Database songs found | 93.8% | **100%** |
| Songs outside the database flagged | 87.3% | **92.9%** |
| No misidentification | 100% | 100% |
| No false alarm | 73.5% | **100%** |
| Boundary score | −31.0% | **−11.6%** |
| Songs found in one piece | 84.1% | **93.7%** |

## Benchmark Summary (`v0.5.0`)

Evaluated against the `549`-song DB (`1,050` `Original + Karaoke MR` arrangements):

| Real-World Eval Suite | Pipeline | Context | Top-1 | AUROC | TPR @ 1% FAR |
|---|---|---:|---:|---:|---:|
| **Wild Collab C (SYNCROOM) + Streamer D + Streamer E** (19 perf) | Stage-1 only | `24s` | **100.0%** (19/19) | **1.000** | **100.0%** |
| **Wild Collab C (SYNCROOM) + Streamer D + Streamer E** (19 perf) | Stage-1 + Stage-2 | `24s` | **94.7%** (18/19) | **1.000** | **100.0%** |
| **Untouched Streamer A** (24 songs, cross-VOD) | Stage-1 + Stage-2 | `16s` | **75.0%** (36/48) | **0.878** | **70.8%** |
| **Untouched Streamer A** (24 songs, cross-VOD) | Stage-1 + Stage-2 | `24s` | **70.8%** (17/24) | **0.854** | **75.0%** |

See [`docs/v050-db-only-handoff.md`](./docs/v050-db-only-handoff.md) and [`docs/experiments.md`](./docs/experiments.md) for the full ablation & progression log.

## Demo

Live demo: https://ranolp.github.io/live-caught/ (full-length stream timelines; DB range probe at `/db/`). The timelines come from `v0.6.0`. `scripts/build_demo_timelines_fast.py` builds them, `scripts/export_site_timelines.py` writes them to `web/public/timelines/`, and the app lives in `web/`.

## Repository Layout

```text
src/live_caught/
  frontend.py      # Fast 16 kHz STFT -> 144-bin log-CQT & chroma frontend
  models.py        # CQT-ResNet-P (winner) + comparison backbones
  catalog.py       # Self-managed canonical UUIDv4 SongWork registry
  vectordb.py      # External multi-arrangement INT8 shingle vector DB
  httpdb.py        # Constant-RAM Acoustic B+Tree & HTTP Range reader (lcvt1)
  retrieval.py     # ShingleIndex, AS-Norm, slope-1 diagonal & long-context matching
  dataset.py       # Real-audio ffmpeg loader + float16 CQT disk cache
  baseline_dsp.py  # Zero-training 2DFTM-Chroma DSP floor
  train.py         # Symmetric InfoNCE contrastive loss & GPU CQT augmentations
  synth.py         # Deterministic synthetic stress-test generator
catalog/
  works.jsonl      # Self-managed canonical UUIDv4 song table (630+ works)
scripts/           # Data collection, catalog seeding, training, and release export
benchmarks/        # CPU latency, synthetic, and real-audio open-set benchmarks
docs/              # Handoff, architecture research, model design, and experiment log
```

## Quickstart

```bash
uv sync --python 3.12

# Profile 1-thread CPU ONNX INT8 latency
uv run python benchmarks/bench_cpu_latency.py

# Run zero-training DSP baseline on synthetic open-set stress test
uv run python benchmarks/bench_dsp_openset.py

# Train DB-only CQT-ResNet-P from scratch (Original/MR + CC-BY 4.0 LibriSpeech)
uv run python scripts/train_db_only.py --steps 2500 --batch-size 64

# Build uniform UUIDv4 Music Vector DB (Original + Karaoke MR only)
uv run python scripts/build_v030_db.py

# Export partitioned constant-RAM HTTP DB (ready for GitHub Pages / R2 / S3)
uv run python scripts/export_http_db.py --from-release latest --output-dir site --verify
```

## Static HTTP & GitHub Pages Distribution (`lcvt1`)
- `src/live_caught/httpdb.py` packs any `.lcvdb.npz` into a **64 KB-leaf Acoustic B+Tree** (`PQ16` residuals + sorted per-leaf `deflate-raw` + CSLS hubness) plus cold per-song **4-bit `sqrt`-companded `deflate-raw` Stage-2 + `SongWork` meta## Release Assets (`v0.6.0`)
Download from GitHub Releases:
- `cqt_resnet_p_db_only_8s_v0.6.0_int8.onnx` — `1.38 MB` INT8 ONNX encoder (same graph as `v0.5.0`; `scripts/export_onnx.py`)
- `cqt_resnet_p_db_only_8s_v0.6.0.pt` — `5.36 MB` PyTorch FP32 weights
- `singing_head_v0.6.0.pt` — `0.10 MB` singing / not-singing head on the encoder's pre-head features
- `live_caught_music_db_v0.6.0.lcvdb.npz` — `70.37 MB` Music Vector DB (`912` songs, `1,376` `Original + Karaoke MR` sources)
- `catalog_works_v0.6.0.jsonl` + `catalog_artists_v0.6.0.jsonl` — canonical UUIDv4 works (with source URLs) and artists

json` on GitHub Pages while serving overflow packs from Cloudflare R2 or S3 with zero client changes.

## Release Assets (`v0.5.0`)
Download from GitHub Releases:
- `cqt_resnet_p_db_only_8s_v0.5.0_int8.onnx` — `1.31 MB` INT8 ONNX encoder (`9.51 ms` on 1 CPU thread)
- `cqt_resnet_p_db_only_8s_v0.5.0.pt` — `5.12 MB` PyTorch FP32 weights
- `live_caught_music_db_v0.5.0.lcvdb.npz` — `48.93 MB` External INT8 UUIDv4 Music Vector DB (`549` unique UUIDv4 songs, `1,050` uniform Stage-1 + Stage-2 `Original + Karaoke MR` arrangements)
- `catalog_works_v0.5.0.jsonl` — `762` canonical UUIDv4 song works
- `catalog_sources_v0.5.0.jsonl` — `778` `"how to get"` source URL recipes (`Original` + `Karaoke MR`, zero raw audio blobs stored)

## License
Apache-2.0
