"""Real-audio dataset & manifest loader for paired (reference, 切り抜き cover clip) data."""

from __future__ import annotations

from dataclasses import dataclass
import hashlib
import json
from pathlib import Path
import subprocess
import numpy as np

from .frontend import LogFreqFrontend


@dataclass(frozen=True)
class ClipEntry:
    """One paired or negative audio entry in a JSONL manifest.

    Example JSONL lines:
      {"work_id": "w_001", "title": "Song A", "split": "val", "role": "reference", "audio_path": "data/refs/w_001.opus"}
      {"work_id": "w_001", "title": "Song A", "split": "val", "role": "cover_clip", "audio_path": "data/clips/clip_001.opus", "key_shift": -2, "streamer": "ch_a"}
      {"work_id": null, "title": "talk_01", "split": "val", "role": "negative", "audio_path": "data/neg/talk_01.opus", "streamer": "ch_a"}
    """

    work_id: str | None
    title: str
    split: str  # "train" | "val" | "test" | "cohort"
    role: str  # "reference" | "cover_clip" | "negative"
    audio_path: str
    streamer: str | None = None
    key_shift: int | None = None
    start_s: float | None = None
    end_s: float | None = None


def load_manifest(path: str | Path) -> list[ClipEntry]:
    entries: list[ClipEntry] = []
    with open(path, "r", encoding="utf-8") as f:
        for line in f:
            line = line.strip()
            if not line or line.startswith("#"):
                continue
            obj = json.loads(line)
            entries.append(
                ClipEntry(
                    work_id=obj.get("work_id"),
                    title=obj.get("title", ""),
                    split=obj.get("split", "val"),
                    role=obj.get("role", "cover_clip"),
                    audio_path=obj["audio_path"],
                    streamer=obj.get("streamer"),
                    key_shift=obj.get("key_shift"),
                    start_s=obj.get("start_s"),
                    end_s=obj.get("end_s"),
                )
            )
    return entries


def decode_audio_16k_mono(
    audio_path: str | Path,
    sample_rate: int = 16_000,
    start_s: float | None = None,
    end_s: float | None = None,
) -> np.ndarray:
    """Decode any audio/video file via ffmpeg into float32 mono PCM at 16 kHz."""
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.3f}"]
    cmd += ["-i", str(audio_path)]
    if end_s is not None:
        if start_s is not None:
            cmd += ["-t", f"{max(0.1, end_s - start_s):.3f}"]
        else:
            cmd += ["-to", f"{end_s:.3f}"]
    cmd += ["-ac", "1", "-ar", str(sample_rate), "-f", "f32le", "pipe:1"]
    proc = subprocess.run(cmd, capture_output=True, check=True)
    return np.frombuffer(proc.stdout, dtype=np.float32).copy()


def load_or_compute_cqt(
    audio_path: str | Path,
    frontend: LogFreqFrontend,
    cache_dir: str | Path = "data/cqt_cache",
) -> np.ndarray:
    """Return cached float32 log-CQT (F, T) from float16 disk cache, computing once if missing."""
    p = Path(audio_path).resolve()
    cfg = frontend.cfg
    key = hashlib.sha1(
        f"{p}|{p.stat().st_size}|{cfg.sample_rate}|{cfg.n_fft}|{cfg.hop_length}|{cfg.n_bins}".encode()
    ).hexdigest()[:16]
    cdir = Path(cache_dir)
    cdir.mkdir(parents=True, exist_ok=True)
    cpath = cdir / f"{key}.npy"
    if cpath.exists():
        return np.load(cpath).astype(np.float32)
    aud = decode_audio_16k_mono(p, sample_rate=cfg.sample_rate)
    cqt = frontend.log_cqt(aud, cmvn=False)
    np.save(cpath, cqt.astype(np.float16))
    return cqt
