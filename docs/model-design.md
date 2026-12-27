# Core Model Design: Lightweight Short-Clip Live Song Detection

> **Scope**: `live-caught` builds the **core short-clip song detection model** (`short audio clip -> null | RealEntry`). Singing/speech VAD/AED (e.g., FireRedVAD AED) is an **external upstream pipeline** and is out of scope for this model, though our model must still reject leaked non-singing clips and unknown songs cleanly as `null`.

---

## 1. Problem Formulation

Given a short mono audio clip $x_t$ (16 kHz, e.g., **4–8 seconds**, optionally streamed at 1–2s hops) from a live singing broadcast, and a reference catalog $\mathcal{C}$ of known songs (typically 100–1,000 songs per streamer songbook, or larger):

$$f(x_t, \mathcal{C}) \longrightarrow \texttt{null} \;\;|\;\; \{\texttt{songId}, \texttt{confidence}, \texttt{offsetMs}, \texttt{semitone?}\}$$

### Domain Characteristics (Live Singing Over MR)
Our problem sits in a distinct sweet spot between **Audio Fingerprinting (AFP)** and **Cover Song / Version Identification (CSI / VI)**:

| Axis | Classical / Neural AFP | General Cover Song ID (CSI/VI) | **LiveCaught (Live Singing Over MR)** |
|---|---|---|---|
| **Clip length** | 1–5s | 20s–full track | **4–8s** (streamed w/ 1s hop) |
| **Tempo / structure** | Identical (or slight stretch) | Arbitrary rearrangement | **Nearly identical** (±5–10%, karaoke MR) |
| **Pitch / Key** | Usually fixed (except Panako) | Arbitrary (±6 semitones) | **Integer key shift** (typically −6 to +6 semitones) |
| **Timbre / Vocals** | Same recording + noise/RIR | Completely different instruments | **Live vocals over original or karaoke MR**, reverb, mic EQ, stream codec (AAC/Opus), TTS/SFX |
| **Open-set `null`** | Essential (high precision) | Rarely evaluated (closed-set MAP) | **Essential** (unknown songs + VAD-leaked talk/BGM) |
| **Compute budget** | Tiny CPU | Heavy GPU (50M–200M params) | **Single-threaded CPU / SIMD WASM** (< 30 ms/shingle, INT8 ≤ 3 MB) |

**Key takeaway**: We do *not* need a 200M-parameter model to handle jazz-piano reinterpretations of rock songs, *nor* can we rely on exact spectral peak hashes that collapse under live vocals + key shifts + karaoke MR differences.

---

## 2. Prior Work Survey & Lessons Learned

This section covers the models we borrowed from. Live song and setlist identification (Wang 2014, the ASID benchmark of Yesiler 2021, Nowon 2026), karaoke and singing datasets, VTuber tools, commercial services and DJ-mix monitoring, each with dataset and checkpoint availability and whether we can run it under our DB conditions, are surveyed in [`docs/prior-work.md`](./prior-work.md) (2026-12-18).

### 2.1 Short-Segment Version / Cover Song Identification
1. **CLEWS** (Serrà et al., Sony AI, ICML 2025, `arXiv:2502.16936`, MIT license, `sony/clews`)
   - **What it does**: Segment-level version matching using ~20s CQT shingles (1s hop), ResNet backbone (~196.8M params), 1024-d embeddings, and a decoupled supervised contrastive loss with pairwise segment distance reductions.
   - **What we take**: Shingle-based matching, weakly-labeled segment contrastive loss, and **use CLEWS as an offline teacher** for knowledge distillation.
   - **Why not deploy directly**: ~196.8M params / 1024-d is far too heavy for single-threaded browser CPU, and 20s shingles are longer than our target latency.

2. **ByteCover3** (ByteDance et al., ICASSP 2023)
   - **What it does**: Short-query CSI using CQT chunks, ResNet50-IBN backbone, 512-d local embeddings, and **Local Alignment Loss (LAL)** (classification + local triplet loss) + two-stage ANN + re-ranking.
   - **What we take**: Local chunk embeddings + Local Alignment Loss concept for short queries.
   - **Why not deploy directly**: ResNet50-IBN is too heavy for CPU/WASM.

3. **CoverHunter** (Liu et al., 2023)
   - **What it does**: CQT + Conformer + attention time pooling with coarse-to-fine training.
   - **What we take**: Attention-based temporal pooling over CQT frames.
   - **Why not deploy directly**: Conformer self-attention is expensive on 1-thread CPU.

4. **CQTNet / Re-MOVE**
   - **What they do**: Exploit the geometry of CQT—where a $k$-semitone key shift is a pure vertical translation—using frequency-translation-equivariant 2D convolutions and pooling over the pitch axis.
   - **What we take**: **Architectural pitch-shift invariance**. Building shift-equivariance into the CNN removes the need for a 13× key-transposed reference database or a huge network capacity to memorize all 12 keys.

### 2.2 Lightweight Neural & Classical Audio Fingerprinting
5. **Neural Audio Fingerprint (NeuralFP)** (Chang et al., ICASSP 2021)
   - **What it does**: 1s log-mel segments (0.5s hop), compact CNN -> 128-d L2-normalized embeddings trained with NT-Xent on noise/RIR/time-offset augmentations; sequence-level offset voting.
   - **What we take**: **128-d L2-normalized unit embeddings**, overlapping shingle hops, and **multi-shingle temporal offset voting** (slope-1 diagonal consistency).

6. **PeakNetFP** (ISMIR 2025) & **GraFPrint** (ICASSP 2025)
   - **What they do**: Replace dense spectrogram CNNs with sparse spectral peak point-clouds (PointNet++ style, 100× fewer params than NeuralFP, robust to 50–200% time-stretch) or k-NN spectrogram graphs (GNN).
   - **What we take**: Sparse-peak representations are promising as an optional ultra-fast **exact-MR fallback/verifier**, though dense CQT features remain stronger when live vocals dominate or the karaoke MR differs from the original studio track.

7. **Olaf / Panako** (AGPL-3.0 — **code cannot be used**)
   - **What we take (algorithmic insight only)**: Panako's CQT relative-peak differences show why relative log-frequency geometry is naturally pitch-shift invariant.

### 2.3 Lightweight CPU/Edge Audio Backbones
8. **BC-ResNet** (Kim et al., Qualcomm, Interspeech 2021)
   - **What it does**: Replaces expensive 2D convolutions with 1D temporal convolutions plus frequency-to-time broadcasted residual connections (10k–300k params; tiny MACs on edge CPUs).
   - **Why it fits**: Ideal candidate for a CQT-adapted student backbone under single-threaded WASM CPU constraints.

9. **EfficientAT** (Schmid et al., ICASSP 2023, MIT license)
   - **What it does**: MobileNetV3-style audio CNNs (`mn04`, `mn10`, 0.12M–5M params) distilled from heavy Audio Spectrogram Transformers.
   - **Why it fits**: Proven distillation recipe (heavy teacher -> tiny MobileNet CNN) with fast CPU inference.

### 2.4 Open-Set Rejection (`null` Detection)
10. **AS-Norm (Adaptive S-Norm)** (from speaker verification / open-set biometric retrieval)
    - Raw cosine similarity drifts with audio degradation, vocal loudness, and song "hubness."
    - Normalizing the score against the top-$K$ most similar impostor shingles (both query-to-cohort and reference-to-cohort) produces a well-calibrated score where a single global threshold achieves low False Acceptance Rate (FAR).

---

## 3. Proposed Model Architecture

### 3.1 Input Frontend: Fast Log-Frequency / CQT Representation
- **Audio**: 16 kHz mono PCM.
- **Transform**: 1024-pt STFT (64 ms window, 640-sample / 40 ms hop -> **25 fps**) projected through a **precomputed sparse log-frequency (pseudo-CQT) filterbank** spanning 7 octaves (C1–C8) at **2 bins/semitone** (168 bins) or **1 bin/semitone** (84 bins) — ablate 84 vs. 168.
  - *Why STFT + sparse filterbank instead of full multi-resolution CQT?* Much faster and simpler in single-threaded WASM/ONNX, while preserving exact vertical-shift equivariance for pitch shifts.
- **Normalization**: `log1p(power)` + per-shingle mean/variance normalization (invariant to broadcast gain and global EQ).
- **Shingle geometry**: **6.0s window** (150 frames @ 25 fps), **1.0s hop** (ablate **4s / 6s / 8s**).

### 3.2 Encoder Backbone Candidates (Target: 0.3M–1.5M params, INT8 ≤ 2 MB)
All neural candidates output a **128-d L2-normalized embedding** per shingle:

1. **Baseline 0 (Zero-Training DSP Floor) — `2DFTM-Chroma`**
   - 12-bin chroma (or 24-bin) over the 6s shingle -> 2D Fourier Transform Magnitude (inherently shift-invariant along both pitch and time!) -> PCA/L2-norm.
   - Purpose: Establish an instant, zero-training lower bound on our benchmark.

2. **Candidate A (Primary) — `CQT-BCResNet`**
   - **Stem**: Frequency-equivariant 2D convs (no frequency positional encoding; kernels spanning 3–7 semitones to capture intervals/harmonics) with mild time/freq downsampling.
   - **Body**: 4 stages of Broadcasted Residual blocks (2D freq-depthwise conv -> freq-pool -> 1D temporal conv -> broadcast back), keeping total params around **0.3M–0.8M**.
   - **Pitch-Invariant Pooling**: Generalized Mean (GeM) or Max+Mean pooling across the frequency axis (collapsing vertical pitch translations) followed by **Attentive Statistics Pooling** across time -> Linear -> **128-d L2-norm**.

3. **Candidate B (Comparison) — `CQT-MobileNetV3` (EfficientAT-Tiny style)**
   - Depthwise-separable inverted residual blocks (~0.5M–1.5M params, width multiplier 0.4–0.75) on the 2D CQT map, with frequency-axis GeM pooling + temporal attention pooling -> **128-d L2-norm**.
   - Purpose: Directly compare against `CQT-BCResNet` on accuracy vs. single-threaded CPU/WASM latency.

### 3.3 Storage & Retrieval Footprint
With **128-d INT8** shingle embeddings at **1s hop** (or **2s hop**):
- 1 song (~240s) = 240 × 128 B = **~30 KB** (or **~15 KB** at 2s hop).
- 300-song streamer songbook = **~9.2 MB** (or **~4.6 MB** at 2s hop).
- Brute-force INT8 dot-product search over 300 songs (72k vectors × 128-d) takes **< 2–5 ms** on 1 CPU core with SIMD—no complex ANN index needed at songbook scale; HNSW/IVF-PQ only needed if scaling to >10k songs.

### 3.4 Open-Set Rejection (`null | RealEntry`) & Offset Recovery
A single shingle similarity score is noisy on degraded live clips. We combine **three complementary signals**:

1. **AS-Norm Score Calibration**:
   - Maintain a small fixed impostor cohort (e.g., 500–2,000 shingles from diverse non-catalog songs + talk/BGM clips).
   - Compute AS-Norm similarity $s_{\text{AS}}(q, r)$ using the top-$K$ ($K=50$) cohort scores.
2. **Top-1 vs. Top-2 Song Margin**:
   - Require $s_{\text{AS}}(\text{top1}) - s_{\text{AS}}(\text{top2}) \ge \delta_{\text{margin}}$ to reject ambiguous generic chord progressions.
3. **Multi-Shingle Diagonal Consistency (Slope-1 Voting)**:
   - Over $M$ consecutive hops (e.g., $M=3$ hops at 1s stride -> 8s total wall time for a 6s shingle), check that matched reference timestamps $(t^{\text{ref}}_1, \dots, t^{\text{ref}}_M)$ satisfy:
     $$t^{\text{ref}}_{k+1} - t^{\text{ref}}_k \approx \Delta t_{\text{hop}} \pm \epsilon \quad (\epsilon \approx 1.0\text{s})$$
   - **Bonus**: This directly yields coarse **`offsetMs`** (`play_offset_ms`) with zero extra model passes. If karaoke lyric sync needs ±30 ms precision later, a lightweight fine-alignment pass (1D onset cross-correlation + 12-bin chroma rotation) runs *only* on the single confirmed winner.

---

## 4. Training & Asymmetric Distillation Strategy

### Two-Stage Training
1. **Stage 1 — General Version Identification Pretraining + Distillation**:
   - **Data**: Public VI datasets (Discogs-VI / SHS100K) + studio tracks.
   - **Offline Teacher**: **CLEWS** (196.8M, MIT) precomputed shingle embeddings on the training set.
   - **Objectives**:
     - **Supervised Contrastive / Sub-center ArcFace loss** on aligned/weakly-aligned shingle pairs.
     - **Relational / Cosine Knowledge Distillation** (aligning student pairwise cosine similarity matrices to teacher's, avoiding dimension mismatch between 1024-d teacher and 128-d student).
2. **Stage 2 — Live-Singing Domain Fine-Tuning**:
   - **Data**: `(reference original/MR shingle, aligned live-singing shingle)` pairs from VODs + SongStudio/YouTube timelines (cleaned via offline DTW alignment).
   - **Domain Augmentation Pipeline** (crucial for "faint degraded cues"):
     - **Pitch shift**: Uniform ±6 semitones (via CQT vertical roll + waveform pitch-shift) + ±50 cent micro-detune.
     - **Tempo jitter**: ±5–8% time-stretch.
     - **Live vocal overlay**: Mix separated/synthetic vocals onto MR (or attenuate/boost vocals in full tracks) at SNR −5 dB to +10 dB.
     - **Broadcast chain**: Room reverb, mic EQ/bandpass, dynamic range compression/ducking, double-transcoding (AAC / Opus 48–128 kbps).
     - **Stream interference**: Random overlay of speech/TTS/SFX/mouse-keyboard clicks.
     - **Hard negatives**: Explicitly include talk, talk+BGM, and non-matching songs in every batch.
3. **Quantization**:
   - Post-training static INT8 quantization (or QAT if accuracy drops > 1%) calibrated on real broadcast audio clips, exported to ONNX for single-threaded SIMD WASM / native CPU inference.

---

## 5. Evaluation Benchmark Design

Before scaling training, we build a **strict, reproducible open-set benchmark** so every architectural and training choice is backed by numbers.

### 5.1 Split Rules
- **Streamer-disjoint** (and song-disjoint for open-set unknown queries): No streamer or recording session overlaps between train/val/test.
- **Reference catalog**: Mix of studio originals and karaoke/official MRs where available.
- **Community setlists are evaluation-only** (decided 2026-12-09): setlists from SongStudio (`api.songstudio.live`) paired with uncut stream VODs serve only as evaluation ground truth, never as model training data, because training on stream audio would break the open-data-only rule and pull each streamer's copyright into the model. A streamer's SongStudio songbook (titles/artists) may be used to decide which songs enter the reference DB. SongStudio setlists carry song order only (no per-song timestamps, no VOD link), so timestamps must be marked separately before they can score segment boundaries.
- **YouTube cover audio may be used for training** (decided by the user 2026-12-20, to raise cross-arrangement cover ID and unaccompanied singing): audio fetched by the YouTube IDs that SHS100K and Discogs-VI-YT list, self-collected, kept local and never redistributed. This relaxes the open-data-only rule for that source only. Covers80 songs are excluded from it so Covers80 stays an eval. Stream audio stays evaluation-only.

### 5.2 Test Slices
1. **Clean / Same-Key Live** (baseline live singing over MR)
2. **Key-Shifted Live** (±1 to ±6 semitones)
3. **Cross-MR** (reference = studio original, query = live singing over TJ/KY/fan karaoke MR)
4. **Heavily Degraded** (low-bitrate codec, loud vocals / faint MR, TTS/SFX interference)
5. **Open-Set Negatives (`null` ground truth)**:
   - Unknown songs (not in reference catalog $\mathcal{C}$)
   - Non-singing VAD leaks (talk, talk + BGM, applause, silence/noise)

### 5.3 Metrics
| Category | Metrics | Target (Initial Goal) |
|---|---|---|
| **Closed-set accuracy** | Top-1, Top-5, MRR @ clip length `{4s, 6s, 8s}` | Top-1 ≥ 90% @ 6s (same-key), ≥ 85% (key-shifted) |
| **Open-set (`null`)** | **TPR @ 1% FAR**, **TPR @ 0.1% FAR**, AUROC | TPR ≥ 80% @ 0.1% FAR (3-hop voting) |
| **Offset accuracy** | % within ±1.0s (coarse shingle), ±80 ms (with fine align) | ≥ 90% within ±1.0s |
| **Efficiency (1-thread CPU / WASM)** | Latency / shingle, INT8 model size, RAM @ 300 songs | < 30 ms/shingle, ≤ 2 MB INT8, < 30 MB RAM |

---

## 6. Recommended Build & Verification Roadmap

1. **M0 — Benchmark & Synthetic Stress-Test Harness** ✅
   - Python project (`pyproject.toml`), fast 16 kHz STFT->log-freq CQT frontend (`src/live_caught/frontend.py`), synthetic live-stream degradation/pitch-shift pipeline (`src/live_caught/synth.py`), AS-Norm + slope-1 diagonal voting (`src/live_caught/retrieval.py`), and real-clip `切り抜き` manifest loader (`src/live_caught/dataset.py`).
2. **M1 — Zero-Training Baseline (`2DFTM-Chroma`) + Single-Thread CPU Profiling** ✅
   - **CPU Latency (1 thread, Ryzen 9 7900X3D, 144 bins = 2 bins/st, 6s = 150 frames)**:
     - Frontend: `1.40 ms` (6s full) / `0.14 ms` (1s hop); 300-song retrieval (72k × 128-d): `0.42 ms`.
     - `CQT-BCResNet-M` (0.32M, 0.37 MB INT8): `2.29 ms` FP32 / `3.28 ms` INT8
     - `CQT-MobileNet-M` (0.55M, 0.58 MB INT8): `2.17 ms` FP32 / `3.86 ms` INT8
     - **`CQT-ResNet-P` (1.33M, 1.31 MB INT8)**: `7.46 ms` FP32 / **`7.16 ms` INT8** (0.72% of 1 native core @ 1 Hz)
     - **`CQT-ResNet-P-L` (2.93M, 2.84 MB INT8)**: `16.64 ms` FP32 / **`14.18 ms` INT8** (1.42% of 1 native core @ 1 Hz)
   - **Takeaway**: Plenty of CPU headroom to prioritize precision with a 1.3M–3M param 2D CQT-ResNet at 2 bins/semitone (144 bins).
3. **M2 — Neural Candidate Sanity Check (RTX 4070 Ti, 240 disjoint train songs, 6s / 144 bins, `AS-Norm M=3`)** ✅
   - `2DFTM-Chroma` (DSP floor): `live_degraded_key` Top-1 **48.3%** (AUROC 0.747), `heavy_degraded` Top-1 **18.3%** (AUROC 0.536).
   - `CQT-BCResNet-M` (0.32M): `live_degraded_key` Top-1 **35.0%** (AUROC 0.698) — **dropped**: frequency-axis averaging inside every BC-ResBlock destroys harmonic interval structure under key-shift + degradation.
   - `CQT-MobileNet-M` (0.55M): `live_degraded_key` Top-1 **86.7%** (AUROC 0.857), `heavy_degraded` Top-1 **61.7%** (AUROC 0.813).
   - **`CQT-ResNet-P` (1.33M, winner)**: `live_degraded_key` Top-1 **93.3%** (AUROC **0.905**), `heavy_degraded` Top-1 **83.3%** (AUROC **0.858**).
   - **Key finding for next iteration**: Purely permutation-invariant temporal pooling (`AttentiveStatsPool`) blurs within-shingle temporal order, limiting diagonal offset voting (`Off≤1.5s` ~32%) and `TPR@1%FAR` (~35%). Next model revision should use **order-preserving temporal pyramid pooling** (e.g., 2–3 ordered temporal segments) + **same-song different-offset hard negatives** so diagonal voting sharply separates true matches from unknown songs.
4. **M3 — Real `切り抜き` (Cover Clip) Dataset & Validation** (Next)
   - Primary real-data source: **歌枠切り抜き (real singing-stream cover clips)** paired with studio original / MR references via `manifest.jsonl` (`src/live_caught/dataset.py`), plus out-of-catalog clips & talk/BGM negatives.
   - Evaluate & fine-tune `CQT-ResNet-P` (with order-preserving temporal head + optional CLEWS teacher distillation) on real `切り抜き` pairs.
