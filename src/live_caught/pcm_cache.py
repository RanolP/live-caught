"""Decoded-PCM cache: 16 kHz mono float32 next to the source file, keyed by source size+mtime."""

from __future__ import annotations

import json
from pathlib import Path

import numpy as np

from .dataset import decode_audio_16k_mono

SR = 16_000


def _paths(src: Path) -> tuple[Path, Path]:
    stem = src.with_suffix("")
    return stem.with_name(stem.name + ".16k.f32.npy"), stem.with_name(stem.name + ".16k.f32.json")


def _key(src: Path) -> dict:
    st = src.stat()
    return {"size": st.st_size, "mtime_ns": st.st_mtime_ns}


def load_pcm_16k(src: str | Path, max_s: float | None = None) -> tuple[np.ndarray, str]:
    """Return (float32 mono 16 kHz audio, 'warm'|'cold'|'partial'). Cold decode fills the cache."""
    src = Path(src)
    npy, side = _paths(src)
    if npy.exists() and side.exists():
        try:
            if json.loads(side.read_text()) == _key(src):
                pcm = np.load(npy, mmap_mode="r")
                if max_s:
                    pcm = pcm[: int(max_s * SR)]
                return np.array(pcm, dtype=np.float32), "warm"
        except Exception:
            pass
    if max_s:  # partial decode; do not poison the cache with a truncated file
        return decode_audio_16k_mono(src, sample_rate=SR, end_s=max_s)[: int(max_s * SR)], "partial"
    aud = decode_audio_16k_mono(src, sample_rate=SR)
    pcm = np.ascontiguousarray(aud, dtype=np.float32)  # exact: int16 quantisation changes quiet-passage decisions
    tmp = npy.with_name(npy.name + ".tmp.npy")
    np.save(tmp, pcm)
    tmp.replace(npy)
    side.write_text(json.dumps(_key(src)))
    return aud, "cold"
