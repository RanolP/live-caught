# live-caught

Lightweight, CPU-first model for detecting songs (`null | RealEntry`) from short, degraded live singing audio clips (live vocals over karaoke MR, ±6 semitone key shifts, multi-speaker SYNCROOM collabs, stream compression & chatter) — with a scalable **external UUIDv4 INT8 vector DB**. The DB holds only official Originals and Karaoke MRs; training adds open speech and noise negatives (CC-BY 4.0 LibriSpeech, Zeroth-Korean and MUSAN for `v0.6.0`).

## Architecture at a Glance

- **Core Model (`CQT-ResNet-P`, `1.33M` params, `1.38 MB` quantized ONNX)**:
  - Input: `16 kHz` mono PCM → fast STFT + sparse `144`-bin log-CQT (`2 bins/semitone`, `25 fps`, `8.0s` = `200` frames; `< 1.5 ms` CPU).
  - Pitch-shift equivariant 2D ResNet + `FreqGeMPool` + `AttentiveStatsPool` → `128-d` L2-normalized embedding.
  - **1-Thread CPU ONNX latency** per `8.0s` shingle (`v0.6.0`, one machine): **`9.19 ms`** with QUInt8 weights, `39.4 ms` with QInt8 weights.
- **External Multi-Arrangement Vector DB (`ExternalVectorDB`)**:
  - Keyed by self-managed canonical **UUIDv4 `song_id`** ([`catalog/works.jsonl`](./catalog/works.jsonl)); external IDs (SongStudio, MusicBrainz, VocaDB, TJ/KY) are aliases only.
  - Stores multiple reference arrangements (`Original/MV`, `TJ/KY Karaoke MR`) under the same UUIDv4.
  - Adding a new song requires **zero retraining**—just embed its reference audio and append `(uuidv4, vectors)`.
- **Progressive Long-Context Matching (`8s → 16s → 24s`)**:
  - Fast lock at `8s` when confidence + margin is high; accumulates slope-1 diagonal votes across `2s`-hop shingles up to `16–24s` (zero extra model passes) to catch signature guitar riffs, top notes, and chorus hooks.
- **External Pipeline Boundary**: Singing/speech VAD/AED gating (e.g., FireRedVAD AED) and browser/overlay UI live outside this model (consumed by `chan-necessity`, Apache-2.0).

## Benchmark Summary (`v0.7.2`)

[LiveSingRangeEval](./docs/live-sing-range-eval.md) runs each model over a full, uncut stream as it would live and compares its timeline with hand labels on a 0.1 s grid. Scores are the mean over the two `dev` VODs A1 `3TCowdo4WN4` and A2 `8Xlc9NOKjMY`; `scripts/score_site_eval.py` computes them and the row definitions are in that doc.

| Row | `v0.5.0` | `v0.6.0` | `v0.7.0` | `v0.7.1` | **`v0.7.2`** |
|---|---:|---:|---:|---:|---:|
| Overall | 57.5% | 69.3% | 82.4% | 82.4% | 82.4% |
| Time labelled correctly | 87.4% | 95.2% | 98.0% | 98.0% | 98.0% |
| Database songs found | 93.8% | 100% | 100% | 100% | 100% |
| Songs outside the database flagged | 87.3% | 92.9% | 92.9% | 92.9% | 92.9% |
| No misidentification | 100% | 100% | 100% | 100% | 100% |
| No false alarm | 73.5% | 100% | 100% | 100% | 100% |
| Boundary score | −31.0% | −11.6% | 36.6% | 36.6% | 36.6% |
| Songs found in one piece | 84.1% | 93.7% | 96.7% | 96.7% | 96.7% |

## Benchmark Summary (`v0.5.0`)

Evaluated against the `549`-song DB (`1,050` `Original + Karaoke MR` arrangements):

| Real-World Eval Suite | Pipeline | Context | Top-1 | AUROC | TPR @ 1% FAR |
|---|---|---:|---:|---:|---:|
| **Wild Collab C (SYNCROOM) + Streamer D + Streamer E** (19 perf) | Stage-1 only | `24s` | **100.0%** (19/19) | **1.000** | **100.0%** |
| **Wild Collab C (SYNCROOM) + Streamer D + Streamer E** (19 perf) | Stage-1 + Stage-2 | `24s` | **94.7%** (18/19) | **1.000** | **100.0%** |
| **Untouched Streamer A** (24 songs, cross-VOD) | Stage-1 + Stage-2 | `16s` | **75.0%** (36/48) | **0.878** | **70.8%** |
| **Untouched Streamer A** (24 songs, cross-VOD) | Stage-1 + Stage-2 | `24s` | **70.8%** (17/24) | **0.854** | **75.0%** |

See [`docs/experiments.md`](./docs/experiments.md) for the full ablation & progression log.

## Demo

Live demo: https://ranolp.github.io/live-caught/ (full-length stream timelines; DB range probe at `/db/`). The timelines come from `v0.7.0` (the `v0.6.0` weights and DB with offline boundary refinement). `scripts/build_demo_timelines_fast.py` builds them, `scripts/export_site_timelines.py` writes them to `web/public/timelines/`, and the app lives in `web/`.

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
  works.jsonl      # Self-managed canonical UUIDv4 song table (951 works)
scripts/           # Data collection, catalog seeding, training, and release export
benchmarks/        # CPU latency, synthetic, and real-audio open-set benchmarks
docs/              # Handoff, architecture research, model design, DB build, eval, and experiment log
```

## Quickstart

```bash
uv sync --python 3.12

# Profile 1-thread CPU ONNX INT8 latency
uv run python benchmarks/bench_cpu_latency.py

# Run zero-training DSP baseline on synthetic open-set stress test
uv run python benchmarks/bench_dsp_openset.py

# Build the Music Vector DB from catalog/works.jsonl with the released encoder (docs/db-build.md)
uv run python scripts/build_db.py all --model artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0.pt

# Export partitioned constant-RAM HTTP DB (ready for GitHub Pages / R2 / S3)
uv run python scripts/export_http_db.py --from-release latest --output-dir site --verify
```

## Static HTTP & GitHub Pages Distribution (`lcvt1`)
- `src/live_caught/httpdb.py` packs any `.lcvdb.npz` into a **64 KB-leaf Acoustic B+Tree** (`PQ16` residuals + sorted per-leaf `deflate-raw` + CSLS hubness) plus cold per-song **4-bit `sqrt`-companded `deflate-raw` Stage-2 + `SongWork` metadata blobs** inside `<= 16 MiB` pack files served over CORS-safelisted HTTP `Range` requests (`206 Partial Content`).
- `.github/workflows/deploy-db-pages.yml` exports a GitHub Release `.lcvdb.npz`, builds `web/`, and deploys both to GitHub Pages (enable **Settings → Pages → Source: GitHub Actions**). It triggers on a published release, but the `github-pages` environment protection rejects a run on a tag ref, so deploy from `main` with `gh workflow run deploy-db-pages.yml --ref main -f release_tag=<tag>`.
- With compression enabled by default, `v0.4.0`'s 627-song DB shrinks from `58.49 MB` (`.lcvdb.npz`) to **`14.30 MB`** (`1.4%` of GitHub Pages' 1 GB limit), fitting up to **~44,000 songs** directly on GitHub Pages. Beyond 1 GB, pass `--stage1-origin` / `--stage2-origin` (with `--omit-remote-packs`) to keep `manifest.json` on GitHub Pages while serving overflow packs from Cloudflare R2 or S3 with zero client changes.

## Release Assets (`v0.7.2`)
Download from GitHub Releases. The ONNX encoders are exported from the `v0.6.0` weights and take a dynamic batch `N`:
- `cqt_resnet_p_db_only_8s_v0.7.2_int8.onnx` — `1.38 MB` INT8 ONNX encoder (`scripts/export_onnx.py`)
- `cqt_resnet_p_db_only_8s_v0.7.2_uint8.onnx` — `1.38 MB` QUInt8 ONNX encoder (`9.05 ms` vs `37.9 ms` for INT8 per window on the same CPU thread)
- `cqt_resnet_p_db_only_8s_v0.7.2_fp16.onnx` — `2.67 MB` float16 ONNX encoder with float32 input and output
- `cqt_resnet_p_db_only_8s_v0.7.2_singing_uint8.onnx` and `_singing_fp16.onnx` — `1.40 MB` / `2.72 MB` ONNX encoder plus singing head: outputs `embedding` `[N, 128]` and `singing` `[N]` (P(singing)) from one pass. On 296 real windows the `v0.6.0` QUInt8 export agrees with the PyTorch head at `p > 0.5` on `98.6%` (max `|ΔP|` `0.061`).
  - `scripts/export_onnx.py <weights.pt> <stem>` writes `<stem>_int8.onnx`, `<stem>_uint8.onnx` and `<stem>_fp16.onnx`; on 32 random probes run as one batch, cosine to PyTorch is at least `0.99971` (INT8, QUInt8) and `1.00000` (float16). `scripts/export_onnx.py <weights.pt> <stem> <singing_head.pt>` also writes `<stem>_singing_uint8.onnx` and `<stem>_singing_fp16.onnx`.
  - Input `cqt` `[N, 1, 144, 200]` comes from `live_caught.frontend.encoder_windows(pcm_16k)`, which turns 16 kHz mono PCM into z-scored 8 s log-CQT windows every 2 s. `frontend.py` needs only numpy.
- `cqt_resnet_p_db_only_8s_v0.6.0.pt` — `5.36 MB` PyTorch FP32 weights
- `singing_head_v0.6.0.pt` — `0.10 MB` singing / not-singing head on the encoder's pre-head features
- `live_caught_music_db_v0.6.0.lcvdb.npz` — `70.37 MB` Music Vector DB (`912` songs, `1,376` `Original + Karaoke MR` sources)
- `catalog_works_v0.6.0.jsonl` + `catalog_artists_v0.6.0.jsonl` — canonical UUIDv4 works (with source URLs) and artists

## Making a release

From the repository root, use a CUDA-capable PyTorch environment with the recordings and baseline named in [`configs/site_timelines.json`](./configs/site_timelines.json).

```bash
uv run python scripts/release.py v0.8.0 --weights encoder.pt --head head.pt --db db.lcvdb.npz --works works.jsonl --artists artists.jsonl
```

The build writes the versioned assets to `artifacts/release/`, updates the site timelines and eval tables, and puts `SHA256SUMS` and `notes.md` in `data/release_build/v0.8.0/`. Add `--out data/release_build/test` to preview all outputs in that directory. For a pipeline-only release, `--reuse-assets-from v0.6.0` uses the existing inputs (weights, head, DB, catalog) under their original filenames and exports the ONNX encoders from them under the new version. Pass `--merges merge_map.json` if the reviewed labels need a work ID remap.

Commit the site and README updates before repeating the build with `--publish` on a clean `main`. That option pushes `main`, creates the GitHub release, and dispatches the Pages deploy from `main`.

## Release Assets (`v0.5.0`)
Download from GitHub Releases:
- `cqt_resnet_p_db_only_8s_v0.5.0_int8.onnx` — `1.31 MB` INT8 ONNX encoder (`9.51 ms` on 1 CPU thread)
- `cqt_resnet_p_db_only_8s_v0.5.0.pt` — `5.12 MB` PyTorch FP32 weights
- `live_caught_music_db_v0.5.0.lcvdb.npz` — `48.93 MB` External INT8 UUIDv4 Music Vector DB (`549` unique UUIDv4 songs, `1,050` uniform Stage-1 + Stage-2 `Original + Karaoke MR` arrangements)
- `catalog_works_v0.5.0.jsonl` — `762` canonical UUIDv4 song works
- `catalog_sources_v0.5.0.jsonl` — `778` `"how to get"` source URL recipes (`Original` + `Karaoke MR`, zero raw audio blobs stored)

## License
Apache-2.0
