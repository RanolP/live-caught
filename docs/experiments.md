# Experiment Log (v0.1.0 — 2026-12-08 ~ 2026-12-09)

All neural training ran on a single **NVIDIA RTX 4070 Ti (12 GB, PyTorch CUDA `bf16`)**. All CPU latency benchmarks ran **single-threaded (`intra_op=1, inter_op=1`)** via ONNX Runtime on an **AMD Ryzen 9 7900X3D**. Evaluation sets are strictly song-disjoint (and streamer-disjoint for unseen-streamer suites).

---

## 1. Single-Threaded CPU Latency & Model Sizing (M1)
Frontend (16 kHz STFT → 144-bin log-CQT, 2 bins/semitone, 25 fps): `1.40 ms` (6s full) / **`0.14 ms`** (1s incremental hop).
Brute-force retrieval (300 songs = 72k × 128-d): **`0.42 ms`** (`9.2 MB` INT8 DB).

| Model (`144` bins, 2 bins/st) | Window | Params | INT8 Size | 1-Thread CPU INT8 |
|---|---:|---:|---:|---:|
| `CQT-BCResNet-M` | 6.0s | 0.32M | 0.37 MB | 3.28 ms |
| `CQT-MobileNet-M` | 6.0s | 0.55M | 0.58 MB | 3.86 ms |
| **`CQT-ResNet-P`** | **6.0s** | **1.33M** | **1.31 MB** | **7.16 ms** |
| **`CQT-ResNet-P` (v0.1.0 release)** | **8.0s** | **1.33M** | **1.31 MB** | **9.51 ms** |
| `CQT-ResNet-P-L` | 6.0s | 2.93M | 2.84 MB | 14.18 ms |

**Takeaway**: Plenty of single-thread CPU headroom to prioritize precision with a 1.33M-param 2D CQT-ResNet at 2 bins/semitone.

---

## 2. Backbone & Architectural Ablations (M2)

### Synthetic Open-Set Stress Test (240 disjoint train songs → 60 catalog / 30 unknown / 30 talk, 6s `AS-Norm M=3`)
| Model | `live_degraded_key` Top-1 / AUROC | `heavy_degraded` (3dB) Top-1 / AUROC | Verdict |
|---|---:|---:|---|
| `2DFTM-Chroma` (DSP floor) | 48.3% / 0.747 | 18.3% / 0.536 | Baseline floor |
| `CQT-BCResNet-M` (0.32M) | 35.0% / 0.698 | 21.7% / 0.666 | **Dropped**: freq averaging in every block destroys harmonic intervals |
| `CQT-MobileNet-M` (0.55M) | 86.7% / 0.857 | 61.7% / 0.813 | Good, behind ResNet-P |
| `CQT-ResNet-V2` (Ordered3 + same-song offset negs) | 66.7% / 0.761 | 58.3% / 0.648 | **Dropped**: repeated choruses act as false negatives in InfoNCE |
| **`CQT-ResNet-P` (1.33M, pure BN + `AttentiveStatsPool`)** | **93.3% / 0.905** | **83.3% / 0.858** | **Winner** |

### Other Key Architectural Findings
- **`CQT-ResNet-P-L` (2.93M)** overfitted on 135 real single-recording songs (`80.6%` vs `87.5%` for `1.33M` `CQT-ResNet-P`).
- **`InstanceNorm2d` (IBN-a)** normalized talk clips to unit variance per channel and collapsed talk AUROC (`0.97 → 0.53`). Pure **BatchNorm** (`CQT-ResNet-P`) preserves strong talk rejection (`0.93–0.98` AUROC).
- **Stage-2 Top-5 frame sequence verification** and **`score + α·(top1 - top2)` margin** both improved open-set precision.

---

## 3. Real-Audio Progression (M3 — Universal Training)

Training pool (strictly disjoint from all eval songs & unseen streamers): `150` `Streamer A` `切り抜き` songs + `89` auto-aligned cross-VOD pairs + `66` `Original ↔ Live` pairs + `67` `TJ/KY Karaoke MR ↔ Live` pairs + `11` VOD talk slices, with GPU CQT augmentations (±6st pitch shift, ±6% tempo, 6-band EQ, real talk mixing, SpecAugment). All streamer identities and raw source URLs are anonymized in this repository.

### Suite A: Untouched `Streamer A` 24-Song Eval (`72` cross-VOD queries, `45` unknown, `14` talk)
| Stage | DB Mode | Context | Top-1 | AUROC (all/unk/talk) | TPR @ 1% FAR |
|---|---|---:|---:|---|---:|
| `2DFTM-Chroma` (DSP) | `Live` only | 6s (`M=3`) | 79.2% | 0.871 / 0.877 / 0.849 | 61.1% |
| `CQT-ResNet-P` (real self-sup) | `Live` only | 6s (`M=3`) | 87.5% | 0.892 / 0.873 / 0.953 | 66.7% |
| `CQT-ResNet-P` (cross-perf) | `Live` only | 6s (`M=3`) | 90.3% | 0.905 / 0.890 / 0.955 | 76.4% |
| **`CQT-ResNet-P Univ-v2` (8s)** | **Multi-Arr (`Orig+TJ MR+Live`)** | **8s** | 90.3% | 0.963 / 0.957 / 0.976 | 84.7% |
| **`CQT-ResNet-P Univ-v2` (8s)** | **Multi-Arr (`Orig+TJ MR+Live`)** | **24s** | **91.7%** (22/24) | **0.981** / 0.981 / **0.982** | **91.7%** |

### Suite B: Unseen `Streamer B` (0% training data) → `199`-Song External UUIDv4 DB
| Stage | DB Mode | Context | Top-1 | AUROC (all/unk/talk) | TPR @ 1% FAR |
|---|---|---:|---:|---|---:|
| `2DFTM-Chroma` (DSP) | `Streamer A` only | 6s (`M=3`) | 44.4% (16/36) | 0.494 / 0.525 / 0.419 | 22.2% |
| `CQT-ResNet-P` (single-singer train) | `Streamer A` only | 6s (`M=3`) | 63.9% (23/36) | 0.782 / 0.730 / 0.906 | 47.2% |
| `CQT-ResNet-P` (Univ `Orig↔Live`) | `Orig + Live` | 6s (`M=1`) | 80.6% (29/36) | 0.888 / 0.856 / 0.964 | 50.0% |
| **`CQT-ResNet-P Univ-v2` (8s)** | **`Orig + TJ MR + Live`** | **8s** | 86.1% (31/36) | 0.851 / 0.850 / 0.852 | 63.9% |
| **`CQT-ResNet-P Univ-v2` (8s)** | **`Orig + TJ MR + Live`** | **24s** | **91.7%** (11/12) | **0.941** / **0.951** / 0.917 | **83.3%** |

### Suite C: Wild 3-Stream Benchmark (`216`-Song DB, **ONLY `Original + TJ MR`** for 17 target works)
Streams: 4-person **Yamaha SYNCROOM** collab (`Collab Group C`, solo + rap duets), **`Streamer D`** (J-pop/K-pop/R&B), **`Streamer E`** (explicit **`-1key`** & **`A/S` retake**).

| Model | Context | Top-1 | AUROC (all/unk/talk) | TPR @ 5% FAR | TPR @ 1% FAR |
|---|---:|---:|---|---:|---:|
| `CQT-ResNet-P Univ-v2` (6s) | 6s (`M=1`) | 66.7% (38/57) | 0.800 / 0.749 / 0.888 | 42.1% | 36.8% |
| `CQT-ResNet-P Univ-v2` (8s) | 8s | 80.7% (46/57) | 0.808 / 0.761 / 0.889 | 45.6% | 36.8% |
| `CQT-ResNet-P Univ-v2` (8s) | 16s | 89.5% (34/38) | 0.879 / 0.844 / 0.941 | 68.4% | 65.8% |
| **`CQT-ResNet-P Univ-v2` (8s)** | **24s** | **94.7%** (18/19) | **0.947** / **0.955** / 0.934 | **78.9%** | **78.9%** |

- Zero-shot passed: `-1key` performance (3/3), `A/S` retake (3/3), SYNCROOM multi-speaker rap duet (3/3), all 6 `Streamer D` J-pop/K-pop songs (100% @ 24s), and 7/8 `Collab Group C` SYNCROOM tracks.

---

## 4. Full 627-Song Scale Benchmark (`v0.2.0` Music DB)
- **DB**: `live_caught_music_db_v0.2.0.lcvdb.npz` (`19.13 MB`, **`627` unique UUIDv4 songs**, `143,077` INT8 shingles @ 2s hop, multi-arrangement `Original + TJ/KY MR + Live`).
- **Storage policy**: Stream-embed-and-delete — **zero raw audio blobs retained**; only INT8 vector indices + `778` `"how to get"` source URLs in `catalog/sources.jsonl`.
- **Search latency** (`143,077 × 128`): **`2.35 ms`** median.

| Eval Suite vs. **Full `627`-Song DB** | Context | Top-1 | AUROC (all/unk/talk) | TPR @ 1% FAR |
|---|---:|---:|---|---:|
| **Streamer A (24 songs)** | `16s` | 89.6% (43/48) | 0.946 / 0.946 / 0.945 | **93.8%** |
| **Streamer A (24 songs)** | `24s` | **91.7%** (22/24) | **0.979** / **0.988** / 0.970 | **95.8%** |
| **Wild Collab C + D + E** (Original + Karaoke MR only for targets) | `16s` | 71.1% (27/38) | 0.849 / 0.865 / 0.822 | 57.9% |
| **Wild Collab C + D + E** (Original + Karaoke MR only for targets) | `24s` | **78.9%** (15/19) | **0.880** / **0.910** / 0.829 | **68.4%** |

---

## 5. Stage-2 FFT Multi-Signal Reranker (`Bass Chroma + DLNCO + Onset Flux`, `v0.3.0`)
- **Discovery**: Stage-1 (`RawCos ∪ CSLS`) already achieves **`100.0%` Top-5 Recall** on the 627-song DB.
- **Stage-2**: Runs FFT-accelerated 2D `(offset × 12-semitone)` Z-score fused cross-correlation of **Bass Chroma (`C2–C4`, vocal-free)** + **DLNCO (note attacks)** + **4-band Onset Flux** on Top-8 candidates only (`~16–20 ms` CPU across all arrangements, stored as compact INT8 tracks inside `ExternalVectorDB`).

| Eval Suite vs. **Uniform `627`-Song `v0.3.0` DB** (`1,249` Stage-2 tracks) | Context | Top-1 (`S1 → S1+S2`) | AUROC (`S1 → S1+S2`) | TPR @ 1% FAR (`S1 → S1+S2`) |
|---|---:|---:|---:|---:|
| **Streamer A (24 songs)** | `8s` | 88.9% → **91.7%** | 0.920 → **0.951** | 77.8% → **88.9%** |
| **Streamer A (24 songs)** | `16s` | 89.6% → **91.7%** | 0.949 → **0.961** | 83.3% → **91.7%** |
| **Wild Collab C + D + E** *(Original + Karaoke MR only for targets)* | `8s` | 61.4% → **80.7%** | 0.696 → **0.886** | 26.3% → **50.9%** |
| **Wild Collab C + D + E** *(Original + Karaoke MR only for targets)* | `16s` | 73.7% → **86.8%** | 0.859 → **0.963** | 52.6% → **81.6%** |
| **Wild Collab C + D + E** *(Original + Karaoke MR only for targets)* | `24s` | 78.9% → **89.5%** | 0.876 → **1.000** | 68.4% → **100.0%** |

- **End-to-end 32-minute raw live stream test (`Streamer E`)**: `0` false positives across talk + unknown songs; caught every catalog song within `0–5s` of human timestamps, including exact `-1key` shift and retakes.

### M6 — Stage-3 Bidirectional Slope-1 Stream Tracker & Boundary Timing Benchmark (`v0.4.0`)
- **Motivation**: In continuous 60-minute singing streams, quiet acoustic/piano intros and loud choruses/bridges can briefly drop the active song out of Stage-1 Top-6, causing late starts, early cutoffs, or song splits; meanwhile 16s sliding windows overlap intros by `4–12s` and pull raw `start_s` too early.
- **Implementation (`src/live_caught/tracking.py`, `benchmarks/stream-timing/run.py`)**:
  1. **Online Forward Stage-3 Tracking (`Stage3StreamTracker`)**: 2-window lock confirmation (prevents 1-window talk FPs), strict `±8s` slope-1 verification of the locked song, and internal 16s quiet-interlude bridging (never emits trailing miss windows).
  2. **Peak-Anchored Multi-Arrangement Backward Intro Tracking**: anchors on the highest-`peak_z` window so all arrangements (`Original` + `Karaoke MR`) get exact offsets, then walks backward along `offset_s - Δt` using Global-Argmax Slope-1 Geometric Lock (`|off - pred_off| <= 2.5s`, exact key, `peak_z >= 1.25`).
  3. **Interior `t_zero` Boundary Snapping**: estimates `t_zero = median(start_s - offset_s)` from high-confidence interior windows (`offset_s >= 8s`, `peak_z >= 2.2`) to eliminate sliding-window early-start bias and trim trailing overshoot.
- **60-Minute Continuous Singing Stream Benchmark (`11` songs + `8.5m` MC talk break, `627`-song DB)**:
  - **Song Recall**: `11 / 11` (`100.0%`) | **Precision**: `100.0%` | **Splits**: `0` | **FP/hr**: `0.00`
  - **Start-time MAE**: `5.51s` | **Median AE**: `4.00s` | **Signed Bias**: `+2.75s` (vs. human comment timestamps)
  - **Within Tolerance**: `±3s = 27.3%`, `±5s = 54.5%`, `±10s = 81.8%`

## 6. DB-Only Retraining (`v0.5.0`)

`v0.5.0` re-learned `CQT-ResNet-P` from scratch on `Original` + `TJ/KY Karaoke MR` source audio only, plus CC-BY 4.0 LibriSpeech `dev-clean` speech negatives. The numbers below come from a Colab T4 run whose checkpoint was lost before download. The source list was the legacy `catalog/sources.jsonl`, which has since been folded into `catalog/works.jsonl` and removed.

- **Pair audit:** of `367` songs with both `original` and `karaoke_mr` URLs, `7` shared identical URLs (`360` distinct pairs) and about `25–35%` were noisy `ytsearch1` mismatches (e.g. the wrong song by the same artist).
- **Zero-mean FFT alignment:** raw non-negative chroma alignment hit flat-spectrum correlation hubs (`peak_z = 1.1–1.5` on genuine pairs). Subtracting the per-frame mean across the 12 pitch classes (`Bass + CENS + DLNCO + Onset`, 2D full-song FFT) separates genuine `(Original, Karaoke MR)` pairs (`peak_z = 5.57–11.70`, `99–100%` locally aligned 8 s chunks) from mismatches (`peak_z = 1.42–2.21`), giving about `220+` clean cross-arrangement pairs (about `3.4×` the `66` single-streamer pairs of `v0.1.0`/`v0.4.0`).
- **Synthetic live-over-MR CQT augmentation (`augment_db_to_live_cqt`):** `±6` semitone pitch shifts, batched `grid_sample` `±6%` tempo stretch, `C4–C7` vocal-band donor overlay, room-reverb temporal blur, 6-band mic EQ, SpecAugment, and LibriSpeech speech/chatter mixing.
- **Colab training pool:** `125` train / `20` val aligned pairs + `366` non-eval DB tracks + `155` LibriSpeech clips (`2,000` steps, `batch_size=64`, `8.0s` window). All `40` eval songs (`25` positive candidates + `15` unknown negatives) were excluded from training.
- **Eval DB:** `210` songs / `413` `Original + Karaoke MR` arrangements, the same for both models. **Negatives:** `15` held-out unknown songs + `12` real Japanese/Korean talk-stream clips.

### Suite 1: 21 Unseen Public Utawaku Live Covers (`-3` to `+4` semitones)

| Pipeline | Context | `v0.4.0` Top-1 | DB-Only Top-1 | `v0.4.0` AUROC (all/talk) | DB-Only AUROC (all/talk) | `v0.4.0` TPR@1% | DB-Only TPR@1% |
|---|---:|---:|---:|---|---|---:|---:|
| **Stage-1 only** | `8s` | 73.0% | **81.0%** (+8.0) | 0.808 / 0.846 | **0.853 / 0.969** | **47.6%** | 12.7% |
| **Stage-1 only** | `16s` | 90.5% | **97.6%** (+7.1) | 0.908 / 0.917 | **0.943 / 0.988** | **73.8%** | 28.6% |
| **Stage-1 only** | `24s` | 95.2% | **100.0%** (+4.8) | 0.936 / 0.913 | **0.967 / 0.984** | **71.4%** | 66.7% |
| **Stage-1 + Stage-2** | `8s` | 87.3% | **88.9%** (+1.6) | 0.876 / 0.932 | **0.927 / 0.964** | **61.9%** | 60.3% |
| **Stage-1 + Stage-2** | `16s` | 97.6% | **97.6%** (0.0) | **0.993 / 0.997** | 0.982 / 0.994 | **92.9%** | 83.3% |
| **Stage-1 + Stage-2** | `24s` | 95.2% | **100.0%** (+4.8) | 0.974 / 0.980 | **1.000 / 1.000** | 95.2% | **100.0%** |

- At `24s`, `v0.4.0` missed `텔레캐스터 비보이 (+3st)` while DB-Only got `21/21` (`0` misses).
- Stage-1-only `TPR @ 1% FAR` at `8s`/`16s` was pulled down by a single high-scoring unknown-song outlier despite higher overall AUROC (`0.853` vs `0.808` at `8s`) and much stronger talk rejection (`0.969` vs `0.846`).

### Suite 2: 20 Held-Out Key-Shifted Degraded `Karaoke MR → Original`-Only DB (`±1–5` st)

| Pipeline | Context | `v0.4.0` Top-1 | DB-Only Top-1 | `v0.4.0` AUROC | DB-Only AUROC | `v0.4.0` TPR@1% | DB-Only TPR@1% |
|---|---:|---:|---:|---:|---:|---:|---:|
| **Stage-1 only** | `8s` | 46.7% | **70.0%** (+23.3) | 0.646 | **0.843** | 16.7% | **36.7%** |
| **Stage-1 only** | `16s` | 62.5% | **90.0%** (+27.5) | 0.726 | **0.886** | 25.0% | **55.0%** |
| **Stage-1 only** | `24s` | 65.0% | **80.0%** (+15.0) | 0.796 | **0.894** | 30.0% | **70.0%** |
| **Stage-1 + Stage-2** | `8s` | 51.7% | **75.0%** (+23.3) | 0.705 | **0.865** | 35.0% | **55.0%** |
| **Stage-1 + Stage-2** | `16s` | 77.5% | **100.0%** (+22.5) | 0.801 | **0.973** | 35.0% | **77.5%** |
| **Stage-1 + Stage-2** | `24s` | 75.0% | **95.0%** (+20.0) | 0.737 | **0.948** | 40.0% | **75.0%** |

## 7. Stage-2 Per-Frame Zero-Mean Chroma (`v0.7.0`, opt-in `--zm-stage2`)

Dev VODs only (`3TCowdo4WN4`, `8Xlc9NOKjMY`). The positive windows sit on hand-labelled DB songs, and the negative windows on hand-labelled Not Singing ranges. Both were scored by the repo aligner against the cycle3 DB.

| Window | AUROC raw | AUROC zero-mean |
|---|---|---|
| 5 s | 0.668 | 0.948 |
| 8 s | 0.713 | 0.963 |

Zero-mean changes the whole `peak_z` / `score` scale, so the tracker thresholds were remapped. No sweep was run. The remap rule:

1. Find the percentile each old threshold holds in the raw negative distribution. That distribution is unlocked-window observations over hand Not Singing ranges.
2. Take the value at the same percentile in the zero-mean negative distribution.

| `StreamTrackerConfig` field | Raw | Percentile | Zero-mean |
|---|---|---|---|
| `strong_lock_peak_z` | 3.4 | 99.86 | 3.67 |
| `override_peak_z` | 3.3 | 99.80 | 3.64 |
| `confirm_lock_peak_z` | 2.85 | 99.43 | 3.45 |
| `stay_peak_z` | 2.25 | 85.85 | 2.85 |
| `interior_min_peak_z` | 2.2 | 81.25 | 2.8 |
| `hold_peak_z` | 1.8 | 21.27 | 2.37 |
| `anchor_arr_min_peak_z` | 1.35 | 0.17 | 1.98 |
| `geo_min_peak_z` | 1.25 | 0.03 | 1.9 |
| `strong_lock_score`, `override_score` | 1.25 | 99.06 | 1.067 |
| `confirm_lock_score` | 1.15 | 98.77 | 1.04 |
| `hold_score` | 0.85 | 28.70 | 0.662 |

`min_locked_hits` stays at 6. The "Raw" column holds the values the site build actually runs with. The site build's `--tracker` JSON sets `min_locked_hits`, `hold_peak_z`, `hold_score`, `strong_lock_score` and `confirm_lock_score`, and the other fields keep their library defaults. So for those five fields, the `StreamTrackerConfig` defaults differ from the table.

Pass the zero-mean set as `--tracker` together with `--zm-stage2`:

```json
{"min_locked_hits":6,"strong_lock_peak_z":3.67,"override_peak_z":3.64,"confirm_lock_peak_z":3.45,"stay_peak_z":2.85,"interior_min_peak_z":2.8,"hold_peak_z":2.37,"anchor_arr_min_peak_z":1.98,"geo_min_peak_z":1.9,"strong_lock_score":1.067,"override_score":1.067,"confirm_lock_score":1.04,"hold_score":0.662}
```

Result:

- Live: median detection latency drops from 22.2 / 18.0 s to 13.8 / 13.6 s.
- Offline: `8Xlc9NOKjMY` gains one false segment, which takes `no_false` from 100 to 84.3, or 80.6 after refinement.

The public site therefore stays on raw Stage 2. `STAGE2_ZERO_MEAN` defaults to False.

## 8. Same-DB Baselines: CLEWS and four other public models — 2026-12-18
CLEWS (Sony, ICML 2025) is the strongest public setlist-identification model on the ASID benchmark, which is unavailable to us (`docs/prior-work.md` A4). We ran it, and the other four models of the Zenodo bundle 15045900 (CQTNet, DVINet+, CoverHunterC, ByteCover2x), under our own conditions: the v0.6.0 DB (912 songs, 1,376 arrangements), the dev VODs `3TCowdo4WN4` and `8Xlc9NOKjMY`, and the LiveSingRangeEval scorer.

| Row | v0.7.2 | CLEWS alone | CLEWS in our pipeline |
|---|---|---|---|
| Overall | 80.5 | 44.4 | 82.0 |
| Database songs found | 94.4 | 93.8 | 100.0 |
| No false alarm | 100.0 | 100.0 | 100.0 |
| Boundary score | 34.9 | -98.1 | 34.9 |

Label correction, 2026-12-27: 5688.6-5950.5 s of `8Xlc9NOKjMY` was labelled Unknown Song and is 야화 (`7d5c6bc3-df3a-46af-97c3-384c08fa3c88`), a DB song. The table uses the corrected label. On the old one the Overall row read 82.4, 33.5, 73.5.

- Alone, none of the five models exceeds 44.4 Overall (CLEWS 44.4, CQTNet 20.7, CoverHunterC -0.5, DVINet+ 20.1, ByteCover2x 17.1): a 120 s or 150 s window cannot place song boundaries.
- Swapping only the Stage-1 embeddings in our pipeline gives 78.6 to 82.0. CLEWS and CoverHunterC beat v0.7.2 there because they find 야화 and v0.7.2 does not. Refine, Stage-2 and the singing head dominate the final ranges, so those columns barely separate the models.
- CLEWS costs 196.8M params and 687 ms per 20 s window on one CPU thread; ours is 1.33M params and 12.6 ms per 8 s window in the same torch fp32 harness, frontend included (9.19 ms as the shipped ONNX INT8 encoder).
- Every threshold was picked on the two scored VODs, so these are dev numbers.

Method, all columns, per-model cost, caveats and the reproduction commands: `benchmarks/same-db-baselines/README.md`.
