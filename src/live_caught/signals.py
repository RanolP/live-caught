"""Multi-signal MIR feature extraction & Stage-2 (Offset x 12-Semitone) Fine-Alignment Reranker.

Extracts 4 complementary, pitch-shift-aware signals directly from a 144-bin (2 bins/st,
6 octaves C2-C8, 25 fps) log-CQT in < 0.5 ms CPU:
  1. Bass Chroma (12-d): C2-C4 (65-262 Hz) — naturally immune to live vocals/chatter,
     anchors chord roots & basslines.
  2. CENS Chroma (12-d): C3-C7 macro harmonic progression (smoothed & L2-normalized).
  3. DLNCO (12-d): Decaying Locally-Adaptive Normalized Chroma Onset — sharp pitched note
     attacks (piano chords, guitar riffs, vocal note onsets).
  4. Multi-Band Onset Flux (4-d): Key-invariant rhythmic/percussive attacks across 4 bands
     (kick, snare/low-mid, strum/clap, hi-hat) — anchors rap/hip-hop/SYNCROOM beats.

All signals are downsampled to 5 fps (200 ms frames) for fast Stage-2 (lag x 12-semitone)
cross-correlation and 2D peak-sharpness (Z-score) open-set verification.
"""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class MultiSignalTrack:
    """Compact 5 fps multi-signal representation for Stage-2 alignment (~40 bytes/sec INT8)."""

    bass_chroma: np.ndarray  # (T5, 12) float32, L2-normalized per frame
    cens_chroma: np.ndarray  # (T5, 12) float32, L2-normalized per frame
    dlnco: np.ndarray  # (T5, 12) float32, L2-normalized per frame
    onset_flux: np.ndarray  # (T5, 4) float32, zero-mean unit-norm per band
    fps: float = 5.0


@dataclass(frozen=True)
class AlignmentScore:
    combined_score: float
    peak_zscore: float
    raw_corr: float
    best_offset_s: float
    best_semitone: int  # in [-6, +5]
    bass_corr: float
    cens_corr: float
    dlnco_corr: float
    onset_corr: float


def _fold_octaves_to_12(cqt_band: np.ndarray, bpo: int = 24) -> np.ndarray:
    """Fold (n_oct * bpo, T) -> (12, T) pitch class profile."""
    n_bins, T = cqt_band.shape
    n_oct = n_bins // bpo
    x = cqt_band[: n_oct * bpo].reshape(n_oct, bpo, T).mean(axis=0)  # (bpo, T)
    if bpo != 12:
        x = x.reshape(12, bpo // 12, T).mean(axis=1)
    return x


# Stage-2 per-frame zero-mean: bass chroma and DLNCO are non-negative, so every frame pair correlates positively
# and a constant chroma floor (noise, chatter, reverb) lifts the whole lag x key grid.  Subtracting each frame's
# mean over its 12 bins before the L2 renorm keeps only the pitch-class shape.  Off by default: it moves the whole
# peak_z / score scale, and StreamTrackerConfig's thresholds are set for the raw scale (zero-mean
# thresholds and how they were mapped: docs/experiments.md section 7).
STAGE2_ZERO_MEAN = False


def zero_mean_rows(x: np.ndarray) -> np.ndarray:
    """Per-frame zero-mean then L2-renorm over the last axis (T, 12) -> (T, 12) float32."""
    x = np.asarray(x, dtype=np.float32)
    xc = x - x.mean(axis=1, keepdims=True)
    return (xc / (np.linalg.norm(xc, axis=1, keepdims=True) + 1e-6)).astype(np.float32)


def stage2_view(t: "MultiSignalTrack") -> "MultiSignalTrack":
    """The track as Stage-2 correlates it: bass chroma and DLNCO zero-meaned per frame when STAGE2_ZERO_MEAN."""
    if not STAGE2_ZERO_MEAN:
        return t
    return MultiSignalTrack(zero_mean_rows(t.bass_chroma), t.cens_chroma, zero_mean_rows(t.dlnco), t.onset_flux, t.fps)


def _l2_norm_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return (x / norms).astype(np.float32)


def _downsample_5fps(x_ft: np.ndarray, factor: int = 5) -> np.ndarray:
    """Average-pool (D, T_25fps) -> (T_5fps, D)."""
    D, T = x_ft.shape
    n5 = T // factor
    if n5 == 0:
        return x_ft.mean(axis=1, keepdims=True).T.astype(np.float32)
    return x_ft[:, : n5 * factor].reshape(D, n5, factor).mean(axis=2).T.astype(np.float32)


def extract_multisignal(cqt_144: np.ndarray, bpo: int = 24) -> MultiSignalTrack:
    """Extract 4 complementary 5 fps MIR signals from a (144, T_25fps) log-CQT."""
    # Ensure non-negative energy scale
    x = np.maximum(0.0, cqt_144.astype(np.float32, copy=False))
    F_bins, T = x.shape

    # 1. Bass Chroma: lowest 2 octaves (C2-C4, bins 0..48) — immune to singing voice!
    bass_raw = _fold_octaves_to_12(x[0 : 2 * bpo], bpo=bpo)  # (12, T)
    bass_5 = _l2_norm_rows(_downsample_5fps(bass_raw, 5))

    # 2. CENS-like Chroma: octaves 2..6 (C3-C8, bins 24..144) with local temporal smoothing
    mid_raw = _fold_octaves_to_12(x[bpo : 6 * bpo], bpo=bpo)  # (12, T)
    # 9-frame (360ms) boxcar smoothing for CENS-style robustness
    k_smooth = np.ones(9, dtype=np.float32) / 9.0
    cens_sm = np.apply_along_axis(lambda r: np.convolve(r, k_smooth, mode="same"), 1, mid_raw)
    cens_5 = _l2_norm_rows(_downsample_5fps(cens_sm, 5))

    # 3. DLNCO: Decaying Locally-Adaptive Normalized Chroma Onset (Ewert et al.)
    full_ch = _fold_octaves_to_12(x[: 6 * bpo], bpo=bpo)  # (12, T)
    # Positive temporal derivative (note attacks)
    onset_ch = np.maximum(0.0, np.diff(full_ch, axis=1, prepend=full_ch[:, :1]))
    # Decaying tail over 5 frames (200ms) -> sharp attack + slight timing tolerance
    decay = np.array([1.0, 0.7, 0.45, 0.25, 0.1], dtype=np.float32)
    dlnco_25 = np.apply_along_axis(lambda r: np.convolve(r, decay, mode="full")[:T], 1, onset_ch)
    dlnco_5 = _l2_norm_rows(_downsample_5fps(dlnco_25, 5))

    # 4. Multi-Band Percussive Onset Flux (4 bands across 144 bins, key-shift invariant!)
    flux_25 = np.maximum(0.0, np.diff(x, axis=1, prepend=x[:, :1]))
    edges = np.linspace(0, F_bins, 5, dtype=int)
    bands = np.stack([flux_25[edges[i] : edges[i + 1]].mean(axis=0) for i in range(4)], axis=0)  # (4, T)
    onset_5 = _downsample_5fps(bands, 5)  # (T5, 4)
    # Zero-mean unit-variance per band along time
    onset_5 = (onset_5 - onset_5.mean(axis=0, keepdims=True)) / (onset_5.std(axis=0, keepdims=True) + 1e-5)

    return MultiSignalTrack(
        bass_chroma=bass_5,
        cens_chroma=cens_5,
        dlnco=dlnco_5,
        onset_flux=onset_5.astype(np.float32),
        fps=5.0,
    )


def align_multisignal(
    qry: MultiSignalTrack,
    ref: MultiSignalTrack,
    coarse_offset_s: float | None = None,
    search_radius_s: float = 8.0,
    weights: tuple[float, float, float, float] = (0.25, 0.30, 0.30, 0.15),
) -> AlignmentScore:
    """2D (Offset x 12-Semitone) fine-alignment verification between query & reference tracks.

    Returns combined correlation score, 2D peak Z-score (sharpness above background),
    exact offset_s, and exact semitone shift in [-6, +5].
    """
    Tq = len(qry.cens_chroma)
    Tr = len(ref.cens_chroma)
    if Tr < Tq + 1:
        return AlignmentScore(0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)

    fps = qry.fps
    if coarse_offset_s is not None:
        c_idx = int(round(coarse_offset_s * fps))
        rad = int(round(search_radius_s * fps))
        lo = max(0, c_idx - rad)
        hi = min(Tr - Tq, c_idx + rad)
        if hi < lo:
            lo, hi = 0, Tr - Tq
    else:
        lo, hi = 0, Tr - Tq

    n_lags = hi - lo + 1
    lags = np.arange(lo, hi + 1, dtype=np.int32)
    w_bass, w_cens, w_dlnco, w_onset = weights

    # Compute 1D key-invariant onset flux correlation across all candidate lags
    onset_scores = np.zeros(n_lags, dtype=np.float32)
    if w_onset > 0:
        for li, lag in enumerate(lags):
            r_seg = ref.onset_flux[lag : lag + Tq]
            # Normalized cross-correlation averaged over 4 bands
            onset_scores[li] = float(np.mean(qry.onset_flux * r_seg))

    # Compute 2D (12 semitones x n_lags) harmonic+attack correlation map
    shifts = list(range(-6, 6))  # 12 semitones: -6..+5
    grid = np.zeros((12, n_lags), dtype=np.float32)
    bass_grid = np.zeros((12, n_lags), dtype=np.float32)
    cens_grid = np.zeros((12, n_lags), dtype=np.float32)
    dlnco_grid = np.zeros((12, n_lags), dtype=np.float32)

    for si, sh in enumerate(shifts):
        q_bass = np.roll(qry.bass_chroma, sh, axis=1)
        q_cens = np.roll(qry.cens_chroma, sh, axis=1)
        q_dlnco = np.roll(qry.dlnco, sh, axis=1)
        for li, lag in enumerate(lags):
            b_sc = float(np.sum(q_bass * ref.bass_chroma[lag : lag + Tq]) / Tq) if w_bass > 0 else 0.0
            c_sc = float(np.sum(q_cens * ref.cens_chroma[lag : lag + Tq]) / Tq) if w_cens > 0 else 0.0
            d_sc = float(np.sum(q_dlnco * ref.dlnco[lag : lag + Tq]) / Tq) if w_dlnco > 0 else 0.0
            bass_grid[si, li] = b_sc
            cens_grid[si, li] = c_sc
            dlnco_grid[si, li] = d_sc
            grid[si, li] = w_bass * b_sc + w_cens * c_sc + w_dlnco * d_sc + w_onset * onset_scores[li]

    best_flat = int(np.argmax(grid))
    best_si, best_li = divmod(best_flat, n_lags)
    best_corr = float(grid[best_si, best_li])

    # 2D Peak Z-score: how sharply does (best_offset, best_semitone) stand out above the rest of the 2D grid?
    bg_mean = float(grid.mean())
    bg_std = float(grid.std()) + 1e-5
    peak_z = (best_corr - bg_mean) / bg_std

    best_offset_s = float(lags[best_li]) / fps
    best_semitone = shifts[best_si]
    return AlignmentScore(
        combined_score=best_corr,
        peak_zscore=peak_z,
        raw_corr=best_corr,
        best_offset_s=best_offset_s,
        best_semitone=best_semitone,
        bass_corr=float(bass_grid[best_si, best_li]),
        cens_corr=float(cens_grid[best_si, best_li]),
        dlnco_corr=float(dlnco_grid[best_si, best_li]),
        onset_corr=float(onset_scores[best_li]),
    )


def _fft_xcorr_12(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Fast FFT 2D (12 semitones x n_lags) cross-correlation between q (Tq, 12) and r (Tr, 12)."""
    Tq = q.shape[0]
    Tr = r.shape[0]
    n_lags = Tr - Tq + 1
    nfft = 1 << (Tr + Tq - 1).bit_length()
    Fq = np.fft.rfft(q, n=nfft, axis=0)  # (nfft//2+1, 12)
    Fr = np.fft.rfft(r, n=nfft, axis=0)  # (nfft//2+1, 12)
    # Cross-correlation: sum_t r[t + lag] * q[t] == irfft(Fr * conj(Fq))[lag]
    out = np.empty((12, n_lags), dtype=np.float32)
    for si, sh in enumerate(range(-6, 6)):
        cross = (Fr * np.conj(np.roll(Fq, sh, axis=1))).sum(axis=1)
        out[si] = np.fft.irfft(cross, n=nfft)[:n_lags] / float(Tq)
    return out


def _fft_xcorr_onset(q: np.ndarray, r: np.ndarray) -> np.ndarray:
    """Fast FFT 1D (n_lags,) multi-band onset cross-correlation between q (Tq, B) and r (Tr, B)."""
    Tq, B = q.shape
    Tr = r.shape[0]
    n_lags = Tr - Tq + 1
    nfft = 1 << (Tr + Tq - 1).bit_length()
    Fq = np.fft.rfft(q, n=nfft, axis=0)
    Fr = np.fft.rfft(r, n=nfft, axis=0)
    cross = (Fr * np.conj(Fq)).sum(axis=1)
    return (np.fft.irfft(cross, n=nfft)[:n_lags] / float(Tq * B)).astype(np.float32)


def _z_norm(arr: np.ndarray) -> np.ndarray:
    return (arr - float(arr.mean())) / (float(arr.std()) + 1e-5)


def align_multisignal_fft(
    qry: MultiSignalTrack,
    ref: MultiSignalTrack,
    coarse_offset_s: float | None = None,
    search_radius_s: float = 8.0,
    z_weights: tuple[float, float, float] = (0.45, 0.35, 0.20),
) -> AlignmentScore:
    """Ultra-fast FFT Z-score fused (Bass Chroma + DLNCO + Onset Flux) 2D alignment (~0.2 ms/cand).

    Normalizes each signal's (12-semitone x lag) grid to dimensionless Z-scores before
    fusing, so vocal-free Bass Chroma, pitched-attack DLNCO, and rhythmic Onset Flux
    reinforce cleanly at the exact (offset_s, semitone_shift).
    """
    Tq = len(qry.bass_chroma)
    Tr = len(ref.bass_chroma)
    if Tr < Tq + 2:
        return AlignmentScore(0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)

    fps = qry.fps
    if coarse_offset_s is not None:
        c_idx = int(round(coarse_offset_s * fps))
        rad = int(round(search_radius_s * fps))
        lo = max(0, c_idx - rad)
        hi = min(Tr - Tq, c_idx + rad)
        if hi <= lo:
            lo, hi = 0, Tr - Tq
    else:
        lo, hi = 0, Tr - Tq

    r_end = hi + Tq
    w_bass, w_dlnco, w_onset = z_weights
    qry, ref = stage2_view(qry), stage2_view(ref)

    bass_grid = _fft_xcorr_12(qry.bass_chroma, ref.bass_chroma[lo:r_end])
    dlnco_grid = _fft_xcorr_12(qry.dlnco, ref.dlnco[lo:r_end])
    onset_1d = _fft_xcorr_onset(qry.onset_flux, ref.onset_flux[lo:r_end])

    # Z-normalize each signal independently so scales match cleanly!
    z_grid = (
        w_bass * _z_norm(bass_grid)
        + w_dlnco * _z_norm(dlnco_grid)
        + w_onset * _z_norm(onset_1d)[None, :]
    )

    n_lags = z_grid.shape[1]
    best_flat = int(np.argmax(z_grid))
    best_si, best_li = divmod(best_flat, n_lags)
    peak_z = float(z_grid[best_si, best_li])

    b_c = float(bass_grid[best_si, best_li])
    d_c = float(dlnco_grid[best_si, best_li])
    o_c = float(onset_1d[best_li])
    raw_comb = w_bass * b_c + w_dlnco * d_c + w_onset * max(0.0, o_c)

    best_offset_s = float(lo + best_li) / fps
    # Negative of np.roll shift gives the actual key shift of the query relative to reference!
    best_semitone = -list(range(-6, 6))[best_si]
    return AlignmentScore(
        combined_score=raw_comb,
        peak_zscore=peak_z,
        raw_corr=raw_comb,
        best_offset_s=best_offset_s,
        best_semitone=best_semitone,
        bass_corr=b_c,
        cens_corr=0.0,
        dlnco_corr=d_c,
        onset_corr=o_c,
    )
