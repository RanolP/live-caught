# live-caught

Lightweight, CPU-first model for detecting songs (`null | RealEntry`) from short, degraded live singing audio clips (live vocals over karaoke MR, ±6 semitone key shifts, multi-speaker SYNCROOM collabs, stream compression & chatter) — with a scalable **external UUIDv4 INT8 vector DB**. The DB holds only official Originals and Karaoke MRs; training adds open speech and noise negatives (CC-BY 4.0 LibriSpeech, Zeroth-Korean and MUSAN) and, since `v0.8.0`, cover versions and separated vocals of songs that are not in the evaluation.

## Architecture at a Glance

- **Core Model (`CQTResNetCover(32)`, `1.50M` params)**:
  - Input: `16 kHz` mono PCM → fast STFT + sparse `144`-bin log-CQT (`2 bins/semitone`, `25 fps`, `8.0s` = `200` frames; `< 1.5 ms` CPU).
  - Pitch-shift equivariant 2D ResNet + `FreqGeMPool` + `AttentiveStatsPool` → `128-d` L2-normalized embedding.
  - **1-Thread CPU ONNX latency** per `8.0s` shingle: **`9.32 ms`** with QUInt8 weights, against `8.94 ms` for the `v0.6.0` architecture on the same machine ([benchmarks/cpu-latency](./benchmarks/cpu-latency/README.md)).
- **External Multi-Arrangement Vector DB (`ExternalVectorDB`)**:
  - Keyed by self-managed canonical **UUIDv4 `song_id`** ([`catalog/works.jsonl`](./catalog/works.jsonl)); external IDs (SongStudio, MusicBrainz, VocaDB, TJ/KY) are aliases only.
  - Stores multiple reference arrangements (`Original/MV`, `TJ/KY Karaoke MR`) under the same UUIDv4.
  - Adding a new song requires **zero retraining**—just embed its reference audio and append `(uuidv4, vectors)`.
- **Progressive Long-Context Matching (`8s → 16s → 24s`)**:
  - Fast lock at `8s` when confidence + margin is high; accumulates slope-1 diagonal votes across `2s`-hop shingles up to `16–24s` (zero extra model passes) to catch signature guitar riffs, top notes, and chorus hooks.
- **Start net (`1.14M` params, offline only)**: `--refine --start-net` reads 60 s around a found song and moves its start to where the backing begins. It costs about 1 s of CPU time per song.
- **External Pipeline Boundary**: Singing/speech VAD/AED gating (e.g., FireRedVAD AED) and browser/overlay UI live outside this model (consumed by `chan-necessity`, Apache-2.0).

## Benchmark Summary (`v0.8.0-pre.2`)

[LiveSingRangeEval 1.0.1](./docs/live-sing-range-eval.md) runs each model over a full, uncut stream as it would live and compares its timeline with hand labels on a 0.1 s grid. Scores are the mean over its three VODs, `3TCowdo4WN4` and `8Xlc9NOKjMY` (`dev`) and `y6AVt4Q3aCg` (`test`); `scripts/score_site_eval.py` computes them and the row definitions are in that doc.

| Row | `v0.5.0` | `v0.6.0` | `v0.7.0` | `v0.7.1` | `v0.7.2` | `v0.8.0-pre.1` | **`v0.8.0-pre.2`** |
|---|---:|---:|---:|---:|---:|---:|---:|
| Overall | 25.1% | 53.4% | 63.3% | 63.3% | 63.3% | 66.3% | 66.3% |
| Time labelled correctly | 73.1% | 86.9% | 88.1% | 88.1% | 88.1% | 88.0% | 88.0% |
| Database songs found | 72.9% | 78.1% | 78.1% | 78.1% | 78.1% | 80.8% | 80.8% |
| Songs outside the database flagged | 91.1% | 82.7% | 82.7% | 82.7% | 82.7% | 95.2% | 95.2% |
| No misidentification | −109.3% | 83.0% | 100.0% | 100.0% | 100.0% | 100.0% | 100.0% |
| No false alarm | 10.6% | 38.0% | 42.6% | 42.6% | 42.6% | 33.9% | 33.9% |
| Boundary Detection | −31.6% | −12.4% | 17.2% | 17.2% | 17.2% | 20.3% | 20.3% |
| Song Consolidation | 72.8% | 78.4% | 79.6% | 79.6% | 79.6% | 85.6% | 85.6% |
| Position Detection | 89.0% | 96.0% | 96.1% | 96.1% | 96.1% | 92.3% | **97.6%** |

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

Live demo: https://ranolp.github.io/live-caught/ (full-length stream timelines; DB range probe at `/db/`). The timelines come from `v0.8.0-pre.2`. `scripts/build_demo_timelines_fast.py` builds them, `scripts/export_site_timelines.py` writes them to `web/public/timelines/`, and the app lives in `web/`.

## Repository Layout

```text
src/live_caught/
  frontend.py      # Fast 16 kHz STFT -> 144-bin log-CQT & chroma frontend
  models.py        # CQT-ResNet-P (winner) + comparison backbones
  catalog.py       # Self-managed canonical UUIDv4 SongWork registry
  vectordb.py      # External multi-arrangement INT8 shingle vector DB
  httpdb.py        # Acoustic B+Tree & HTTP Range reader (lcvt1)
  retrieval.py     # ShingleIndex, AS-Norm, slope-1 diagonal & long-context matching
  dataset.py       # Real-audio ffmpeg loader + float16 CQT disk cache
  baseline_dsp.py  # Zero-training 2DFTM-Chroma DSP floor
  train.py         # Symmetric InfoNCE contrastive loss & GPU CQT augmentations
  synth.py         # Deterministic synthetic stress-test generator
catalog/
  works.jsonl      # Self-managed canonical UUIDv4 song table (936 works)
scripts/           # Data collection, catalog seeding, training, and release export
benchmarks/        # One directory per benchmark: runner, README, committed results (index: benchmarks/README.md)
docs/              # Handoff, architecture research, model design, DB build, eval, and experiment log
```

## Quickstart

```bash
uv sync --python 3.12

# Profile 1-thread CPU ONNX INT8 latency
uv run python benchmarks/cpu-latency/run.py

# Run zero-training DSP baseline on synthetic open-set stress test
uv run python benchmarks/synthetic-openset/dsp.py

# Build the Music Vector DB from catalog/works.jsonl with the released encoder (docs/db-build.md)
uv run python scripts/build_db.py all --model artifacts/release/cqt_resnet_p_db_only_8s_v0.8.0.pt

# Export partitioned HTTP DB (ready for GitHub Pages / R2 / S3)
uv run python scripts/export_http_db.py --from-release latest --output-dir site --verify
```

## Static HTTP & GitHub Pages Distribution (`lcvt1`)
- `src/live_caught/httpdb.py` packs any `.lcvdb.npz` into a **64 KB-leaf Acoustic B+Tree** (`PQ32` residuals, 32 bytes per vector, + sorted per-leaf `deflate-raw` + CSLS hubness) plus cold per-song **4-bit `sqrt`-companded `deflate-raw` Stage-2 + `SongWork` metadata blobs** inside `<= 16 MiB` pack files served over CORS-safelisted HTTP `Range` requests (`206 Partial Content`).
- `.github/workflows/deploy-db-pages.yml` exports a GitHub Release `.lcvdb.npz`, builds `web/`, and deploys both to GitHub Pages (enable **Settings → Pages → Source: GitHub Actions**). It triggers on a published release, but the `github-pages` environment protection rejects a run on a tag ref, so deploy from `main` with `gh workflow run deploy-db-pages.yml --ref main`.
- Each release in the workflow's `DB_VERSIONS` is served at `https://ranolp.github.io/live-caught/db/<version>/`. Use the path of the release your encoder comes from: vectors of different encoders do not match. `/db/` without a version stays on `v0.7.2` for clients that already read it. A new release needs its tag added to `DB_VERSIONS` before the deployment.
- With compression enabled by default, `v0.4.0`'s 627-song DB shrinks from `58.49 MB` (`.lcvdb.npz`) to **`14.30 MB`** (`1.4%` of GitHub Pages' 1 GB limit), fitting up to **~44,000 songs** directly on GitHub Pages. Beyond 1 GB, pass `--stage1-origin` / `--stage2-origin` (with `--omit-remote-packs`) to keep `manifest.json` on GitHub Pages while serving overflow packs from Cloudflare R2 or S3 with zero client changes.

## Release Assets (`v0.8.0-pre.2`)
Download from GitHub Releases. The file names keep the `cqt_resnet_p_db_only_8s` stem of earlier releases, but the encoder is `CQTResNetCover(32)` and its vectors only match the `v0.8.0` DB. The ONNX encoders take a dynamic batch `N`:
- `cqt_resnet_p_db_only_8s_v0.8.0-pre.2_int8.onnx` and `_uint8.onnx` — `2.74 MB` ONNX encoders with QInt8 / QUInt8 weights. The first blocks, the temporal neck, the pooling and the output layer stay float32, because fully quantized files drifted from PyTorch on real streams. Prefer `_uint8`: `_int8` is several times slower on the same CPU.
- `cqt_resnet_p_db_only_8s_v0.8.0-pre.2_fp16.onnx` — `3.03 MB` float16 ONNX encoder with float32 input and output
- `cqt_resnet_p_db_only_8s_v0.8.0-pre.2_singing_uint8.onnx` and `_singing_fp16.onnx` — `2.76 MB` / `3.08 MB` ONNX encoder plus singing head: outputs `embedding` `[N, 128]` and `singing` `[N]` (P(singing)) from one pass. On 552 windows of A1 and A2 the QUInt8 file agrees with PyTorch at `p > 0.5` on `99.8%` (max `|ΔP|` `0.106`), with embedding cosine at least `0.9994`.
- `cqt_resnet_p_db_only_8s_v0.8.0-pre.2_singing_uint8_batch.onnx` — `2.78 MB` the `_singing_uint8` encoder for WebGPU batches: each row of a batch is quantized on its own, so it gets what `_singing_uint8` gives that window alone
  - `scripts/export_onnx.py <weights.pt> <stem> [singing_head.pt]` writes them; on 32 random probes run as one batch, cosine to PyTorch is at least `0.9995` (INT8, QUInt8) and `1.0000` (float16).
  - Input `cqt` `[N, 1, 144, 200]` comes from `live_caught.frontend.encoder_windows(pcm_16k)`, which turns 16 kHz mono PCM into z-scored 8 s log-CQT windows every 2 s. `frontend.py` needs only numpy.
- `cqt_resnet_p_db_only_8s_v0.8.0-pre.2.pt` — `6.08 MB` PyTorch FP32 weights
- `singing_head_v0.8.0-pre.2.pt` — `0.10 MB` singing / not-singing head on the encoder's pre-head features
- `start_net_v0.8.0-pre.2.pt` — `4.61 MB` start net for offline refinement (`scripts/build_demo_timelines_fast.py --refine --start-net`)
- `live_caught_music_db_v0.8.0-pre.2.lcvdb.npz` — `80.01 MB` Music Vector DB (`910` songs, `1,327` `Original + Karaoke MR` sources), with band-level rows for finding the position inside a song
- `catalog_works_v0.8.0-pre.2.jsonl` + `catalog_artists_v0.8.0-pre.2.jsonl` — canonical UUIDv4 works (with source URLs) and artists

## Making a release

From the repository root, use a CUDA-capable PyTorch environment with the recordings and baseline named in [`configs/site_timelines.json`](./configs/site_timelines.json).

```bash
uv run python scripts/release.py v0.8.0 --weights encoder.pt --head head.pt --start-net start_net.pt --db db.lcvdb.npz --works works.jsonl --artists artists.jsonl
```

The build writes the versioned assets to `artifacts/release/`, updates the site timelines and eval tables, and puts `SHA256SUMS` and `notes.md` in `data/release_build/v0.8.0/`. Add `--out data/release_build/test` to preview all outputs in that directory. For a pipeline-only release, `--reuse-assets-from v0.6.0` uses the existing inputs (weights, head, DB, catalog) under their original filenames and exports the ONNX encoders from them under the new version. Pass `--merges merge_map.json` if the reviewed labels need a work ID remap.

Commit the site and README updates before repeating the build with `--publish` on a clean `main`. That option pushes `main`, creates the GitHub release, and dispatches the Pages deploy from `main`. With `--publish --prerelease` the release is marked as a pre-release and the live site stays as it is.

The LiveSingRangeEval labels have their own release, tagged `LSREval@<version>`. Set the version and the recordings in [`configs/lsreval.json`](./configs/lsreval.json), then run:

```bash
uv run python scripts/release_eval.py
```

The archive, `SHA256SUMS` and `notes.md` go to `data/release_build/LSREval_<version>/`. `--publish` on a clean `main` pushes `main` and creates the GitHub release. It does not deploy the site or become the latest release.

## Release Assets (`v0.5.0`)
Download from GitHub Releases:
- `cqt_resnet_p_db_only_8s_v0.5.0_int8.onnx` — `1.31 MB` INT8 ONNX encoder (`9.51 ms` on 1 CPU thread)
- `cqt_resnet_p_db_only_8s_v0.5.0.pt` — `5.12 MB` PyTorch FP32 weights
- `live_caught_music_db_v0.5.0.lcvdb.npz` — `48.93 MB` External INT8 UUIDv4 Music Vector DB (`549` unique UUIDv4 songs, `1,050` uniform Stage-1 + Stage-2 `Original + Karaoke MR` arrangements)
- `catalog_works_v0.5.0.jsonl` — `762` canonical UUIDv4 song works
- `catalog_sources_v0.5.0.jsonl` — `778` `"how to get"` source URL recipes (`Original` + `Karaoke MR`, zero raw audio blobs stored)

## License
The code is Apache-2.0. The `v0.8.0` weights (encoder, singing head) and the vector DB made with them are for non-commercial use only: part of the encoder's training vocals was separated with DeFormer (CC BY-NC 4.0). The weights up to `v0.7.2` do not have this restriction.
