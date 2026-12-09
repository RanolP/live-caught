"""Fast 16 kHz STFT -> log-frequency (pseudo-CQT) and chroma frontend."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np


@dataclass(frozen=True)
class LogFreqConfig:
    sample_rate: int = 16_000
    n_fft: int = 1024
    hop_length: int = 640  # 40 ms -> 25 fps
    fmin: float = 65.40639132514966  # C2
    n_octaves: int = 6  # C2 (65.4 Hz) -> C8 (4186 Hz), well below 8 kHz Nyquist
    bins_per_octave: int = 12  # 12 (72 bins) or 24 (144 bins)

    @property
    def n_bins(self) -> int:
        return self.n_octaves * self.bins_per_octave

    @property
    def fps(self) -> float:
        return self.sample_rate / self.hop_length


def _build_logfreq_filterbank(cfg: LogFreqConfig) -> np.ndarray:
    """Build a Gaussian-weighted triangular log-frequency filterbank (n_bins, n_freqs)."""
    n_freqs = cfg.n_fft // 2 + 1
    fft_freqs = np.linspace(0.0, cfg.sample_rate / 2.0, n_freqs, dtype=np.float64)

    n_bins = cfg.n_bins
    # Center frequencies spaced geometrically: fmin * 2^(k / bins_per_octave)
    k = np.arange(n_bins, dtype=np.float64)
    centers = cfg.fmin * (2.0 ** (k / cfg.bins_per_octave))
    lows = cfg.fmin * (2.0 ** ((k - 1.0) / cfg.bins_per_octave))
    highs = cfg.fmin * (2.0 ** ((k + 1.0) / cfg.bins_per_octave))

    fb = np.zeros((n_bins, n_freqs), dtype=np.float32)
    df = cfg.sample_rate / cfg.n_fft
    for i in range(n_bins):
        lo, c, hi = lows[i], centers[i], highs[i]
        # Ensure at least one FFT bin is covered at low frequencies
        half_w = max(0.5 * (hi - lo), df)
        lo_eff = max(0.0, c - half_w)
        hi_eff = min(cfg.sample_rate / 2.0, c + half_w)
        up = (fft_freqs - lo_eff) / max(c - lo_eff, 1e-9)
        down = (hi_eff - fft_freqs) / max(hi_eff - c, 1e-9)
        w = np.maximum(0.0, np.minimum(up, down))
        s = w.sum()
        if s > 0:
            w /= s
        fb[i] = w.astype(np.float32)
    return fb


class LogFreqFrontend:
    """Fast CPU/WASM-friendly log-frequency spectrogram & chroma extractor."""

    def __init__(self, cfg: LogFreqConfig | None = None) -> None:
        self.cfg = cfg or LogFreqConfig()
        self.window = np.hanning(self.cfg.n_fft).astype(np.float32)
        self.filterbank = _build_logfreq_filterbank(self.cfg)  # (F, n_fft//2+1)

    def stft_power(self, audio: np.ndarray) -> np.ndarray:
        """Compute power spectrogram (n_freqs, T) from 1D float32 audio."""
        x = np.asarray(audio, dtype=np.float32)
        n_fft = self.cfg.n_fft
        hop = self.cfg.hop_length
        if len(x) < n_fft:
            x = np.pad(x, (0, n_fft - len(x)))
        n_frames = 1 + (len(x) - n_fft) // hop
        # Strided framing (zero-copy view)
        stride = x.strides[0]
        frames = np.lib.stride_tricks.as_strided(
            x, shape=(n_frames, n_fft), strides=(hop * stride, stride)
        )
        windowed = frames * self.window[None, :]
        spec = np.fft.rfft(windowed, n=n_fft, axis=1)
        power = (spec.real * spec.real + spec.imag * spec.imag).T  # (n_freqs, T)
        return power.astype(np.float32, copy=False)

    def log_cqt(self, audio: np.ndarray, cmvn: bool = True) -> np.ndarray:
        """Return log-frequency spectrogram of shape (n_bins, T)."""
        power = self.stft_power(audio)
        mag = self.filterbank @ power  # (n_bins, T)
        feat = np.log1p(mag * 100.0)
        if cmvn:
            mean = feat.mean()
            std = feat.std() + 1e-5
            feat = (feat - mean) / std
        return feat.astype(np.float32, copy=False)

    def chroma(self, audio: np.ndarray) -> np.ndarray:
        """Return 12-bin octave-folded chroma of shape (12, T), L2-normalized per frame."""
        power = self.stft_power(audio)
        cqt_pow = self.filterbank @ power  # (n_octaves * bpo, T)
        bpo = self.cfg.bins_per_octave
        # Fold octaves -> (bpo, T)
        folded = cqt_pow.reshape(self.cfg.n_octaves, bpo, -1).sum(axis=0)
        if bpo != 12:
            # Average sub-semitone bins into 12 pitch classes
            sub = bpo // 12
            folded = folded.reshape(12, sub, -1).mean(axis=1)
        folded = np.log1p(folded * 100.0)
        norms = np.linalg.norm(folded, axis=0, keepdims=True) + 1e-6
        return (folded / norms).astype(np.float32, copy=False)

    def slice_shingles(
        self,
        feat: np.ndarray,
        window_s: float = 6.0,
        hop_s: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Slice (F, T) feature map into shingles (N, F, W) and start times (N,)."""
        win_frames = int(round(window_s * self.cfg.fps))
        hop_frames = max(1, int(round(hop_s * self.cfg.fps)))
        T = feat.shape[1]
        if T < win_frames:
            pad = win_frames - T
            feat = np.pad(feat, ((0, 0), (0, pad)), mode="constant")
            T = win_frames
        starts = np.arange(0, T - win_frames + 1, hop_frames, dtype=np.int64)
        shingles = np.stack([feat[:, s : s + win_frames] for s in starts], axis=0)
        offsets_s = starts.astype(np.float32) / float(self.cfg.fps)
        return shingles, offsets_s
