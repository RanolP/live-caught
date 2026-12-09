"""Zero-training DSP baseline: 2D Fourier Transform Magnitude on Chroma (2DFTM-Chroma)."""

from __future__ import annotations

import numpy as np

from .frontend import LogFreqFrontend


class TwoDFTMChromaEncoder:
    """Pitch-shift and time-shift invariant 2DFTM-Chroma shingle encoder.

    Reference: Bertin-Mahieux & Ellis (ISMIR 2012), "Large-Scale Cover Song
    Recognition Using the 2D Fourier Transform Magnitude".
    """

    def __init__(
        self,
        frontend: LogFreqFrontend,
        n_time_coeffs: int = 16,
    ) -> None:
        self.frontend = frontend
        self.n_time_coeffs = n_time_coeffs
        # 7 unique pitch-frequency bins (rfft of 12) * n_time_coeffs
        self.embed_dim = 7 * n_time_coeffs

    def encode_chroma_shingles(self, chroma_shingles: np.ndarray) -> np.ndarray:
        """Encode (N, 12, W) chroma shingles -> (N, D) L2-normalized embeddings."""
        # Remove per-shingle DC to emphasize harmonic motion
        x = chroma_shingles - chroma_shingles.mean(axis=(1, 2), keepdims=True)
        # 2D FFT: pitch axis (len 12) is circularly shift-invariant in magnitude;
        # time axis magnitude captures rhythmic/harmonic modulation spectrum.
        spec = np.fft.fft2(x, axes=(1, 2))
        mag = np.abs(spec)
        # Pitch axis is real-valued -> conjugate symmetric (keep 0..6 = 7 bins)
        t_k = min(self.n_time_coeffs, mag.shape[2])
        feat = mag[:, :7, :t_k].reshape(x.shape[0], -1).astype(np.float32)
        if t_k < self.n_time_coeffs:
            feat = np.pad(feat, ((0, 0), (0, self.embed_dim - feat.shape[1])))
        feat = np.log1p(feat)
        norms = np.linalg.norm(feat, axis=1, keepdims=True) + 1e-6
        return (feat / norms).astype(np.float32, copy=False)

    def encode_audio(
        self,
        audio: np.ndarray,
        window_s: float = 6.0,
        hop_s: float = 1.0,
    ) -> tuple[np.ndarray, np.ndarray]:
        """Extract chroma shingles and return (embeddings, offsets_s)."""
        chroma = self.frontend.chroma(audio)
        shingles, offsets = self.frontend.slice_shingles(
            chroma, window_s=window_s, hop_s=hop_s
        )
        return self.encode_chroma_shingles(shingles), offsets
