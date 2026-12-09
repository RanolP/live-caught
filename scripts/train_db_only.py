"""Train CQT-ResNet-P from scratch using ONLY DB source audio (no live-stream data).

Data sources:
  1. `catalog/sources.jsonl` (`Original` + `TJ/KY Karaoke MR` URLs) — streamed to float16
     log-CQT cache (`data/cqt_cache_sources/`, zero raw audio blobs retained).
  2. Zero-pretrained-model `(Original, Karaoke MR)` pair alignment & mismatch filtering
     via per-frame zero-mean 2D FFT cross-correlation (`Bass + CENS + DLNCO + Onset`),
     producing per-chunk local `(t_orig, t_mr)` anchors resilient to tempo drift & MV intros.
  3. Optional clean-license public speech (`LibriSpeech dev-clean`, CC-BY 4.0) for batch
     hard negatives (`z_neg`) and chatter-overlay augmentation (pass `--no-speech` to ablate
     pure music-only training).

By default (`--exclude-eval-songs`), any `song_id` present in local eval manifests
(`starter_manifest.jsonl`, `wild_targets.json`, `*eval*.jsonl`) is excluded
from training so live testset results measure strict unseen-song generalization.

Usage:
  # Full GPU run (DB sources + CC-BY 4.0 LibriSpeech speech negatives)
  uv run python scripts/train_db_only.py

  # Pure DB-only ablation (no external speech corpus at all)
  uv run python scripts/train_db_only.py --no-speech --tag cqt_resnet_p_db_pure_8s
"""

from __future__ import annotations

import argparse
from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import tarfile
import tempfile
import time
import urllib.request

import numpy as np
import torch
import torch.nn as nn
import torch.nn.functional as F

from live_caught.catalog import SongCatalog
from live_caught.dataset import decode_audio_16k_mono, load_or_compute_cqt
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision, count_params
from live_caught.retrieval import compute_auroc
from live_caught.signals import extract_multisignal
from live_caught.train import ShingleContrastiveLoss

ROOT = Path(__file__).resolve().parents[1]
SOURCES_PATH = ROOT / "catalog" / "sources.jsonl"
WORKS_PATH = ROOT / "catalog" / "works.jsonl"
SOURCE_CQT_CACHE = ROOT / "data" / "cqt_cache_sources"
SPEECH_CQT_CACHE = ROOT / "data" / "cqt_cache_librispeech"
LIBRISPEECH_DEV_CLEAN_URL = "https://www.openslr.org/resources/12/dev-clean.tar.gz"
SR = 16_000


def url_cache_path(url: str, cache_dir: Path = SOURCE_CQT_CACHE) -> Path:
    h = hashlib.sha1(url.encode("utf-8")).hexdigest()[:20]
    return cache_dir / f"{h}.npy"


# ---------------------------------------------------------------------------
# Zero-pretrained-model zero-mean FFT alignment for (Original, Karaoke MR)
# ---------------------------------------------------------------------------


def _zm_norm_chroma(x: np.ndarray) -> np.ndarray:
    """Zero-mean and L2-normalize each 12-d pitch-class frame to eliminate flat-spectrum hubs."""
    xc = x - x.mean(axis=1, keepdims=True)
    n = np.linalg.norm(xc, axis=1, keepdims=True)
    return np.where(n > 1e-3, xc / np.maximum(n, 1e-6), 0.0).astype(np.float32)


def _full_xcorr_2d(a: np.ndarray, b: np.ndarray, max_lag: int) -> tuple[np.ndarray, np.ndarray]:
    """2D (12 semitones x lag) overlap-normalized FFT cross-correlation."""
    Ta = a.shape[0]
    Tb = b.shape[0]
    nfft = 1 << (Ta + Tb - 1).bit_length()
    Fa = np.fft.rfft(a, n=nfft, axis=0)
    Fb = np.fft.rfft(b, n=nfft, axis=0)
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    ov = np.maximum(1, np.minimum(Ta, Tb + lags) - np.maximum(0, lags)).astype(np.float32)
    grid = np.empty((12, len(lags)), dtype=np.float32)
    for si, sh in enumerate(range(-6, 6)):
        cross = (Fa * np.conj(np.roll(Fb, sh, axis=1))).sum(axis=1)
        xc = np.fft.irfft(cross, n=nfft)
        vals = np.where(lags >= 0, xc[lags % nfft], xc[(nfft + lags) % nfft])
        grid[si] = vals / ov
    return grid, lags


def _full_xcorr_1d(a: np.ndarray, b: np.ndarray, max_lag: int) -> np.ndarray:
    Ta, B = a.shape
    Tb = b.shape[0]
    nfft = 1 << (Ta + Tb - 1).bit_length()
    Fa = np.fft.rfft(a, n=nfft, axis=0)
    Fb = np.fft.rfft(b, n=nfft, axis=0)
    lags = np.arange(-max_lag, max_lag + 1, dtype=np.int32)
    ov = np.maximum(1, np.minimum(Ta, Tb + lags) - np.maximum(0, lags)).astype(np.float32)
    xc = np.fft.irfft((Fa * np.conj(Fb)).sum(axis=1), n=nfft)
    vals = np.where(lags >= 0, xc[lags % nfft], xc[(nfft + lags) % nfft])
    return (vals / (ov * B)).astype(np.float32)


def _znorm(x: np.ndarray) -> np.ndarray:
    return (x - float(x.mean())) / (float(x.std()) + 1e-5)


def align_song_pair_zeromean(
    cqt_orig: np.ndarray,
    cqt_mr: np.ndarray,
    win_frames_25: int = 200,
    min_peak_z: float = 4.5,
    min_chunk_corr: float = 0.30,
    min_chunk_frac: float = 0.25,
) -> dict | None:
    """Align `(Original, Karaoke MR)` from scratch without any pretrained model.

    Returns dict with global `(peak_z, lag_s, semitone)` and locally refined 25-fps
    `(t_orig, t_mr)` chunk anchors, or `None` if the pair fails quality filtering.
    """
    if cqt_orig.shape[1] < win_frames_25 + 25 or cqt_mr.shape[1] < win_frames_25 + 25:
        return None

    so = extract_multisignal(cqt_orig)
    sm = extract_multisignal(cqt_mr)
    To5, Tm5 = len(so.bass_chroma), len(sm.bass_chroma)
    win5 = max(20, win_frames_25 // 5)
    if To5 < win5 + 10 or Tm5 < win5 + 10:
        return None

    max_lag = min(int(min(To5, Tm5) * 0.6), 450)  # up to +-90s
    bo_z, bm_z_raw = _zm_norm_chroma(so.bass_chroma), _zm_norm_chroma(sm.bass_chroma)
    co_z, cm_z_raw = _zm_norm_chroma(so.cens_chroma), _zm_norm_chroma(sm.cens_chroma)
    do_z, dm_z_raw = _zm_norm_chroma(so.dlnco), _zm_norm_chroma(sm.dlnco)

    g_bass, lags = _full_xcorr_2d(bo_z, bm_z_raw, max_lag)
    g_cens, _ = _full_xcorr_2d(co_z, cm_z_raw, max_lag)
    g_dlnco, _ = _full_xcorr_2d(do_z, dm_z_raw, max_lag)
    g_onset = _full_xcorr_1d(so.onset_flux, sm.onset_flux, max_lag)

    z_grid = (
        0.30 * _znorm(g_bass)
        + 0.35 * _znorm(g_cens)
        + 0.25 * _znorm(g_dlnco)
        + 0.10 * _znorm(g_onset)[None, :]
    )
    best_flat = int(np.argmax(z_grid))
    bi, bl = divmod(best_flat, len(lags))
    peak_z = float(z_grid[bi, bl])
    if peak_z < min_peak_z:
        return None

    best_lag_5 = int(lags[bl])  # orig_idx ~= mr_idx + best_lag_5
    roll_sh = list(range(-6, 6))[bi]
    best_semi = -roll_sh

    # Locally refine every 2.0s (10 frames @ 5fps) within +-3.0s to handle tempo drift
    bm_z = np.roll(bm_z_raw, roll_sh, axis=1)
    cm_z = np.roll(cm_z_raw, roll_sh, axis=1)
    dm_z = np.roll(dm_z_raw, roll_sh, axis=1)

    anchors: list[tuple[int, int]] = []
    total_chunks = 0
    max_to_25 = cqt_orig.shape[1] - win_frames_25
    max_tm_25 = cqt_mr.shape[1] - win_frames_25

    for t_m5 in range(5, Tm5 - win5 - 5, 10):
        t_o_center = t_m5 + best_lag_5
        if t_o_center < 15 or t_o_center + win5 + 15 >= To5:
            continue
        total_chunks += 1
        best_c, best_d = -1.0, 0
        for d in range(-15, 16):
            to5 = t_o_center + d
            c = (
                0.35 * float((bo_z[to5 : to5 + win5] * bm_z[t_m5 : t_m5 + win5]).sum() / win5)
                + 0.40 * float((co_z[to5 : to5 + win5] * cm_z[t_m5 : t_m5 + win5]).sum() / win5)
                + 0.25 * float((do_z[to5 : to5 + win5] * dm_z[t_m5 : t_m5 + win5]).sum() / win5)
            )
            if c > best_c:
                best_c, best_d = c, d
        if best_c >= min_chunk_corr:
            t_o25 = int(np.clip((t_o_center + best_d) * 5, 0, max_to_25))
            t_m25 = int(np.clip(t_m5 * 5, 0, max_tm_25))
            anchors.append((t_o25, t_m25))

    if total_chunks == 0 or len(anchors) < max(5, int(total_chunks * min_chunk_frac)):
        return None

    return {
        "peak_z": peak_z,
        "lag_s": best_lag_5 / 5.0,
        "semitone": best_semi,
        "good_chunks": len(anchors),
        "total_chunks": total_chunks,
        "anchors": anchors,
    }


# ---------------------------------------------------------------------------
# Eval-song discovery (for strict zero-leakage split)
# ---------------------------------------------------------------------------


def discover_eval_song_ids(cat: SongCatalog) -> set[str]:
    """Collect any eval `song_id`s present in local eval manifests so training stays song-disjoint."""
    eval_ids: set[str] = set()

    starter = ROOT / "data" / "audio" / "starter_manifest.jsonl"
    if starter.exists():
        for l in starter.read_text(encoding="utf-8").splitlines():
            if l.strip():
                e = json.loads(l)
                if e.get("role") in ("reference", "cover_clip"):
                    w = cat.resolve(title=e.get("title", ""))
                    if w:
                        eval_ids.add(w.song_id)

    for sub_dir in [ROOT / "data" / "audio" / "originals", ROOT / "data" / "audio" / "mr"]:
        if sub_dir.exists():
            for p in sorted(sub_dir.glob("*eval*.jsonl")):
                for l in p.read_text(encoding="utf-8").splitlines():
                    if l.strip() and (sid := json.loads(l).get("song_id")):
                        eval_ids.add(sid)

    wild_targets = ROOT / "data" / "multistreamer" / "wild_targets.json"
    if wild_targets.exists():
        wt = json.loads(wild_targets.read_text(encoding="utf-8"))
        for row in wt.get("targets", []):
            title = row[3] if len(row) > 3 else ""
            w = cat.resolve(title=title)
            if w:
                eval_ids.add(w.song_id)

    wild_dir = ROOT / "data" / "audio" / "wild_eval"
    for sub in ("orig", "mr"):
        d = wild_dir / sub
        if d.exists():
            for f in d.glob("*.opus"):
                eval_ids.add(f.stem)

    # Also check Streamer B timeline comments if present
    ms_dir = ROOT / "data" / "multistreamer"
    if ms_dir.exists():
        ts_re = re.compile(r"^\s*((?:\d{1,2}:)?\d{1,2}:\d{2})\s+(.+?)\s*$")
        for mf in sorted(ms_dir.glob("*_meta.json")):
            try:
                d = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for c in d.get("comments") or []:
                lines = [m.groups() for l in (c.get("text") or "").splitlines() if (m := ts_re.match(l))]
                if len(lines) >= 70:
                    for _, t in lines:
                        w = cat.resolve(title=t)
                        if w:
                            eval_ids.add(w.song_id)

    return eval_ids


# ---------------------------------------------------------------------------
# Stream-CQT-and-delete fetchers (DB sources + CC-BY 4.0 LibriSpeech)
# ---------------------------------------------------------------------------


_YT_DLP_CMD: list[str] | None = None


def _get_yt_dlp_cmd() -> list[str]:
    global _YT_DLP_CMD
    if _YT_DLP_CMD is not None:
        return list(_YT_DLP_CMD)
    if shutil.which("yt-dlp"):
        try:
            subprocess.run(["yt-dlp", "--version"], capture_output=True, check=True, timeout=5)
            _YT_DLP_CMD = ["yt-dlp"]
            return list(_YT_DLP_CMD)
        except Exception:
            pass
    _YT_DLP_CMD = ["uvx", "--from", "yt-dlp[default]", "yt-dlp"]
    return list(_YT_DLP_CMD)


def fetch_source_cqt(
    url: str,
    fe: LogFreqFrontend,
    tmp_dir: Path,
    stem: str,
    cache_dir: Path,
    cookies_from_browser: str | None = None,
    cache_only: bool = False,
) -> np.ndarray | None:
    """Load cached float16/uint8 log-CQT for `url`, or stream-download -> CQT -> delete temp audio."""
    cp = url_cache_path(url, cache_dir)
    if cp.exists():
        try:
            arr = np.load(cp)
            return (arr.astype(np.float32) * 0.05) if arr.dtype == np.uint8 else arr.astype(np.float32)
        except Exception:
            cp.unlink(missing_ok=True)
    if cache_only:
        return None

    out_tmpl = str(tmp_dir / f"{stem}.%(ext)s")
    cmd = _get_yt_dlp_cmd()
    if shutil.which("node"):
        cmd += ["--js-runtimes", "node"]
    cmd += [
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--sleep-requests",
        "0.2",
        "-f",
        "bestaudio[ext=webm]/bestaudio/best",
        "-x",
        "--audio-format",
        "opus",
        "--audio-quality",
        "64K",
        "--print",
        "after_move:%(filepath)s",
        "-o",
        out_tmpl,
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd.append(url)
    audio_path: Path | None = None
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90)
        for line in proc.stdout.splitlines():
            p = Path(line.strip())
            if p.exists() and p.stat().st_size > 10_000:
                audio_path = p
                break
        if audio_path is None:
            return None
        aud = decode_audio_16k_mono(audio_path, sample_rate=SR)
        if len(aud) < SR * 12:
            return None
        cqt = fe.log_cqt(aud, cmvn=False)
        cache_dir.mkdir(parents=True, exist_ok=True)
        tmp_npy = cp.with_suffix(".tmp.npy")
        np.save(tmp_npy, cqt.astype(np.float16))
        tmp_npy.replace(cp)
        return cqt
    except Exception:
        return None
    finally:
        if audio_path is not None:
            audio_path.unlink(missing_ok=True)


def load_or_fetch_speech_cqts(
    fe: LogFreqFrontend,
    min_frames: int,
    speech_dir: Path | None = None,
    cache_dir: Path = SPEECH_CQT_CACHE,
    max_clips: int = 160,
    workers: int = 8,
) -> list[np.ndarray]:
    """Load clean-license speech CQTs (CC-BY 4.0 LibriSpeech dev-clean or user `--speech-dir`)."""
    cache_dir.mkdir(parents=True, exist_ok=True)
    cached = sorted(cache_dir.glob("*.npy"))
    if len(cached) >= min(40, max_clips):
        out = [np.load(p).astype(np.float32) for p in cached[:max_clips]]
        return [c for c in out if c.shape[1] >= min_frames]

    def _encode_audio_files(audio_files: list[Path]) -> list[np.ndarray]:
        # Concatenate short utterances per speaker/folder so every clip is >= 12s
        rng = np.random.default_rng(123)
        by_parent: dict[Path, list[Path]] = defaultdict(list)
        for p in audio_files:
            by_parent[p.parent].append(p)
        groups = list(by_parent.values())
        rng.shuffle(groups)

        def _build_one(idx_paths: tuple[int, list[Path]]) -> np.ndarray | None:
            idx, paths = idx_paths
            chunks = []
            total = 0
            for p in sorted(paths):
                try:
                    a = decode_audio_16k_mono(p, sample_rate=SR)
                except Exception:
                    continue
                chunks.append(a)
                total += len(a)
                if total >= SR * 20:
                    break
            if total < SR * 10:
                return None
            cqt = fe.log_cqt(np.concatenate(chunks), cmvn=False)
            if cqt.shape[1] < min_frames:
                return None
            out_p = cache_dir / f"sp_{idx:04d}.npy"
            np.save(out_p, cqt.astype(np.float16))
            return cqt

        work = []
        idx = 0
        for g in groups:
            # Slice large folders into ~6-file chunks so we get multiple diverse clips
            for s in range(0, len(g), 6):
                work.append((idx, g[s : s + 6]))
                idx += 1
                if len(work) >= max_clips:
                    break
            if len(work) >= max_clips:
                break

        with ThreadPoolExecutor(max_workers=workers) as ex:
            return [c for c in ex.map(_build_one, work) if c is not None]

    if speech_dir is not None:
        exts = {".flac", ".wav", ".opus", ".mp3", ".ogg", ".m4a"}
        files = [p for p in speech_dir.rglob("*") if p.suffix.lower() in exts]
        print(f"Encoding speech hard negatives from {speech_dir} ({len(files)} files)...", flush=True)
        return _encode_audio_files(files)

    # Auto-fetch LibriSpeech dev-clean (CC-BY 4.0, 337 MB, 40 speakers) into temp dir & delete
    print(f"Downloading CC-BY 4.0 LibriSpeech dev-clean for speech negatives ({LIBRISPEECH_DEV_CLEAN_URL})...", flush=True)
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lc_librispeech_") as td:
        tdir = Path(td)
        tgz = tdir / "dev-clean.tar.gz"
        urllib.request.urlretrieve(LIBRISPEECH_DEV_CLEAN_URL, tgz)
        with tarfile.open(tgz, "r:gz") as tf:
            tf.extractall(tdir)
        tgz.unlink(missing_ok=True)
        flacs = sorted(tdir.rglob("*.flac"))
        cqts = _encode_audio_files(flacs)
    print(f"Cached {len(cqts)} LibriSpeech speech CQT clips in {time.perf_counter()-t0:.1f}s (raw audio deleted).", flush=True)
    return cqts


# ---------------------------------------------------------------------------
# DB-to-Live Synthetic CQT Augmentations (DB audio only)
# ---------------------------------------------------------------------------


def cmvn_batch(x: torch.Tensor) -> torch.Tensor:
    mean = x.mean(dim=(2, 3), keepdim=True)
    std = x.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    return (x - mean) / std


def augment_db_to_live_cqt(
    x: torch.Tensor,
    vocal_donor_bank: torch.Tensor | None = None,
    talk_bank: torch.Tensor | None = None,
    max_shift_bins: int = 12,
    apply_live_domain: bool = True,
) -> torch.Tensor:
    """Domain-realistic live-singing CQT augmentation on GPU/CPU `(B, 1, F, T)` (zero CUDA syncs).

    Simulates live singing over MR using ONLY DB audio + public speech:
      - +-6 semitone pitch shift (+-12 bins at 2 bins/st)
      - +-6% tempo stretch
      - Synthetic loud-vocal overlay in vocal band (C4-C7, bins 48..120) from random
        pitch-shifted donor tracks so the encoder learns to see through arbitrary singers
      - Mild temporal reverb blur (25% prob) + smooth spectral tilt + 6-band mic EQ
      - Public speech/chatter mixing (35% prob when `talk_bank` is supplied)
      - SpecAugment (freq + time masking) + mild additive noise + per-shingle CMVN
    """
    B, _, F_bins, T_frames = x.shape
    out = x.clone()

    # 1. Vectorized exact pitch shift (+-6 semitones = +-12 bins) via affine grid (zero Python syncs!)
    if apply_live_domain and max_shift_bins > 0:
        shifts = np.random.randint(-max_shift_bins, max_shift_bins + 1, size=B)
        for i, s in enumerate(shifts.tolist()):
            if s > 0:
                out[i, :, s:, :] = x[i, :, :-s, :]
                out[i, :, :s, :] = 0.0
            elif s < 0:
                out[i, :, :s, :] = x[i, :, -s:, :]
                out[i, :, s:, :] = 0.0

    # 2. Vectorized tempo jitter (+-6% time stretch via single batched grid_sample!)
    if apply_live_domain:
        rates = np.where(np.random.rand(B) < 0.6, np.random.uniform(0.94, 1.06, size=B), 1.0).astype(np.float32)
        theta = torch.zeros((B, 2, 3), device=x.device, dtype=out.dtype)
        # grid_sample x-axis is width (T_frames), y-axis is height (F_bins)
        theta[:, 0, 0] = torch.from_numpy(1.0 / rates).to(x.device, dtype=out.dtype)
        theta[:, 1, 1] = 1.0
        grid = F.affine_grid(theta, out.size(), align_corners=False)
        out = F.grid_sample(out, grid, mode="bilinear", padding_mode="zeros", align_corners=False)

    # 3. Synthetic vocal-band overlay (simulates an arbitrary loud human singing voice over MR)
    if apply_live_domain and vocal_donor_bank is not None and vocal_donor_bank.shape[0] > 1:
        n_v = vocal_donor_bank.shape[0]
        v_mask = (torch.rand((B, 1, 1, 1), device=x.device) < 0.40).float()
        v_idx = torch.randint(0, n_v, (B,), device=x.device)
        v_alpha = torch.rand((B, 1, 1, 1), device=x.device) * 0.25 + 0.10
        donor = vocal_donor_bank[v_idx]
        band = torch.zeros((1, 1, F_bins, 1), device=x.device)
        lo_b, hi_b = min(48, F_bins), min(120, F_bins)
        band[:, :, lo_b:hi_b, :] = 1.0
        out = out + v_mask * v_alpha * donor * band

    # 4. Mild room-reverb temporal smearing (25% prob)
    if apply_live_domain:
        reverb_mask = (torch.rand((B, 1, 1, 1), device=x.device) < 0.25).float()
        blurred = F.avg_pool2d(out, kernel_size=(1, 5), stride=1, padding=(0, 2))
        out = out * (1.0 - 0.35 * reverb_mask) + blurred * (0.35 * reverb_mask)

    # 5. Smooth spectral tilt + 6-band mic/stream EQ
    f_lin = torch.linspace(-1.0, 1.0, F_bins, device=x.device).view(1, 1, F_bins, 1)
    tilt = (torch.rand((B, 1, 1, 1), device=x.device) * 2.0 - 1.0) * (0.45 if apply_live_domain else 0.25)
    out = out * (1.0 + tilt * f_lin)

    n_bands = 6
    eq_mag = 0.32 if apply_live_domain else 0.18
    band_gains = 1.0 + (torch.rand((B, 1, n_bands, 1), device=x.device) * 2.0 - 1.0) * eq_mag
    band_curve = F.interpolate(band_gains, size=(F_bins, 1), mode="bilinear", align_corners=False)
    out = out * band_curve

    # 6. Public speech/chatter interference mixing (35% prob)
    if apply_live_domain and talk_bank is not None and talk_bank.shape[0] > 0:
        n_t = talk_bank.shape[0]
        mix_mask = (torch.rand((B, 1, 1, 1), device=x.device) < 0.35).float()
        t_idx = torch.randint(0, n_t, (B,), device=x.device)
        alpha = torch.rand((B, 1, 1, 1), device=x.device) * 0.25 + 0.05
        out = out + mix_mask * alpha * talk_bank[t_idx]

    # 7. Vectorized SpecAugment (zero GPU-CPU syncs!) + mild noise
    f_idx = torch.arange(F_bins, device=x.device).view(1, 1, F_bins, 1)
    fw = torch.randint(2, 16, (B, 1, 1, 1), device=x.device)
    f0 = (torch.rand((B, 1, 1, 1), device=x.device) * (F_bins - fw).clamp(min=1)).long()
    f_do = torch.rand((B, 1, 1, 1), device=x.device) < 0.7
    out = out.masked_fill(f_do & (f_idx >= f0) & (f_idx < f0 + fw), 0.0)

    t_idx = torch.arange(T_frames, device=x.device).view(1, 1, 1, T_frames)
    tw = torch.randint(4, 24, (B, 1, 1, 1), device=x.device)
    t0 = (torch.rand((B, 1, 1, 1), device=x.device) * (T_frames - tw).clamp(min=1)).long()
    t_do = torch.rand((B, 1, 1, 1), device=x.device) < 0.7
    out = out.masked_fill(t_do & (t_idx >= t0) & (t_idx < t0 + tw), 0.0)

    noise_scale = torch.rand((B, 1, 1, 1), device=x.device) * (0.16 if apply_live_domain else 0.08)
    out = out + torch.randn_like(out) * noise_scale

    return cmvn_batch(out)


def _select_amp_dtype(device: torch.device) -> torch.dtype:
    if device.type != "cuda":
        return torch.float32
    try:
        bf16_native = torch.cuda.is_bf16_supported(including_emulation=False)
    except TypeError:
        bf16_native = torch.cuda.get_device_capability(device)[0] >= 8
    return torch.bfloat16 if bf16_native else torch.float16


@torch.no_grad()
def eval_db_val(
    model: nn.Module,
    val_pairs: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]],
    talk_cqts: list[np.ndarray],
    win_frames: int,
    device: torch.device,
    seed: int = 2026,
) -> tuple[float, float]:
    """Held-out cross-arrangement (Original <-> pitch-shifted/degraded MR) Top-1 & Speech AUROC."""
    model.eval()
    rng = np.random.default_rng(seed)
    refs, qrys = [], []
    for co, cm, anchors in val_pairs:
        if len(anchors) < 3:
            continue
        idxs = np.linspace(0, len(anchors) - 1, 3, dtype=int)
        for ai in idxs:
            to, tm = anchors[int(ai)]
            refs.append(co[:, to : to + win_frames])
            qrys.append(cm[:, tm : tm + win_frames])
    if not refs:
        model.train()
        return 0.0, 0.5

    t_ref = cmvn_batch(torch.from_numpy(np.stack(refs)[:, None, :, :]).to(device))
    t_qry_raw = torch.from_numpy(np.stack(qrys)[:, None, :, :]).to(device)
    torch.manual_seed(seed)
    t_qry = augment_db_to_live_cqt(t_qry_raw, max_shift_bins=12, apply_live_domain=True)

    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
        zr = model(t_ref).float()
        zq = model(t_qry).float()

    sim = zq @ zr.T
    preds = sim.argmax(dim=1)
    true_songs = torch.arange(len(refs) // 3, device=device).repeat_interleave(3)
    top1 = float((true_songs[preds] == true_songs).float().mean().item())

    speech_auroc = float("nan")
    if talk_cqts:
        sp_clips = []
        for i in range(min(48, len(talk_cqts))):
            tc = talk_cqts[i % len(talk_cqts)]
            st = int(rng.integers(0, max(1, tc.shape[1] - win_frames)))
            sp_clips.append(tc[:, st : st + win_frames])
        t_sp = cmvn_batch(torch.from_numpy(np.stack(sp_clips)[:, None, :, :]).to(device))
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            zsp = model(t_sp).float()
        pos_scores = sim.max(dim=1).values.cpu().numpy()
        neg_scores = (zsp @ zr.T).max(dim=1).values.cpu().numpy()
        speech_auroc = compute_auroc(pos_scores, neg_scores)

    model.train()
    return top1, speech_auroc


def main() -> None:
    ap = argparse.ArgumentParser(description="Train CQT-ResNet-P from scratch using ONLY DB source audio (no live-stream data).")
    ap.add_argument("--window-s", type=float, default=8.0)
    ap.add_argument("--steps", type=int, default=2500)
    ap.add_argument("--batch-size", type=int, default=64)
    ap.add_argument("--lr", type=float, default=1.2e-3)
    ap.add_argument("--warmup-steps", type=int, default=120)
    ap.add_argument("--workers", type=int, default=8)
    ap.add_argument("--min-peak-z", type=float, default=4.5)
    ap.add_argument("--min-chunk-corr", type=float, default=0.30)
    ap.add_argument("--max-songs", type=int, default=None, help="Optional cap on DB songs (for fast smoke tests)")
    ap.add_argument("--exclude-eval-songs", action=argparse.BooleanOptionalAction, default=True)
    ap.add_argument("--exclude-ids-file", type=Path, default=None, help="Optional JSON list of extra song_ids to exclude")
    ap.add_argument("--cache-dir", type=Path, default=SOURCE_CQT_CACHE, help="Directory of cached source CQTs")
    ap.add_argument("--cache-only", action="store_true", help="Only use pre-cached CQTs (skip yt-dlp network fetches)")
    ap.add_argument("--speech", action=argparse.BooleanOptionalAction, default=True, help="Use CC-BY 4.0 speech hard negatives")
    ap.add_argument("--speech-dir", type=Path, default=None, help="Optional local folder of clean-license speech audio")
    ap.add_argument("--cookies-from-browser", type=str, default=os.environ.get("YT_COOKIES_FROM_BROWSER"))
    ap.add_argument("--tag", type=str, default="cqt_resnet_p_db_only_8s")
    ap.add_argument("--seed", type=int, default=2026)
    args = ap.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    win_frames = int(round(args.window_s * 25))
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    cat = SongCatalog.load(WORKS_PATH)

    excluded = discover_eval_song_ids(cat) if args.exclude_eval_songs else set()
    if args.exclude_ids_file is not None and args.exclude_ids_file.exists():
        excluded |= set(json.loads(args.exclude_ids_file.read_text(encoding="utf-8")))
    by_song: dict[str, dict[str, str]] = defaultdict(dict)
    for line in SOURCES_PATH.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        r = json.loads(line)
        if r["song_id"] in excluded:
            continue
        by_song[r["song_id"]][r["kind"]] = r["url"]

    song_items = sorted(by_song.items())
    if args.max_songs is not None:
        # Prioritize paired distinct-URL songs first when capping for smoke tests
        paired_first = [x for x in song_items if "original" in x[1] and "karaoke_mr" in x[1] and x[1]["original"] != x[1]["karaoke_mr"]]
        others = [x for x in song_items if x not in paired_first]
        song_items = (paired_first + others)[: args.max_songs]

    print(
        f"DB-Only Training ({args.tag}) on {device}\n"
        f"  Catalog songs considered: {len(song_items)} (excluded eval song_ids={len(excluded)})\n"
        f"  Source CQT cache: {args.cache_dir} (cache_only={args.cache_only})",
        flush=True,
    )

    # 1. Stream-download & cache float16 CQTs for DB sources (zero raw audio kept)
    t0 = time.perf_counter()
    cqt_map: dict[tuple[str, str], np.ndarray] = {}
    url_jobs: list[tuple[str, str, str]] = []
    for sid, kind_urls in song_items:
        for kind, url in kind_urls.items():
            url_jobs.append((sid, kind, url))

    with tempfile.TemporaryDirectory(prefix="lc_db_only_") as td:
        tdir = Path(td)

        def _fetch_job(idx_job: tuple[int, tuple[str, str, str]]):
            idx, (sid, kind, url) = idx_job
            cqt = fetch_source_cqt(
                url, fe, tdir, f"src_{idx:04d}", args.cache_dir, args.cookies_from_browser, cache_only=args.cache_only
            )
            return sid, kind, cqt

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_fetch_job, ij) for ij in enumerate(url_jobs)]
            for done, fut in enumerate(as_completed(futs), start=1):
                sid, kind, cqt = fut.result()
                if cqt is not None and cqt.shape[1] >= win_frames + 25:
                    cqt_map[(sid, kind)] = cqt
                if done % 50 == 0 or done == len(url_jobs):
                    print(f"  CQT fetch progress: {done}/{len(url_jobs)} ({len(cqt_map)} ok, {time.perf_counter()-t0:.1f}s)", flush=True)

    # 1b. Also load any locally cached non-eval Original / Karaoke MR tracks
    local_cqt_cache = ROOT / "data" / "cqt_cache"
    local_added = 0
    for rel_manifest, kind, path_key in [
        ("data/audio/originals/train_orig_pairs.jsonl", "original", "original_path"),
        ("data/audio/mr/train_mr_pairs.jsonl", "karaoke_mr", "mr_path"),
    ]:
        pm = ROOT / rel_manifest
        if not pm.exists():
            continue
        for line in pm.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            rec = json.loads(line)
            sid = rec.get("song_id")
            if not sid or sid in excluded or (sid, kind) in cqt_map:
                continue
            ap_file = ROOT / rec[path_key]
            if not ap_file.exists():
                continue
            cqt = load_or_compute_cqt(ap_file, fe, local_cqt_cache)
            if cqt.shape[1] >= win_frames + 25:
                cqt_map[(sid, kind)] = cqt
                by_song[sid].setdefault(kind, f"local://{ap_file}")
                local_added += 1
    if local_added:
        song_items = sorted(by_song.items())
        print(f"  Loaded {local_added} local Original/MR tracks from data/cqt_cache (total={len(cqt_map)})", flush=True)

    # 2. Align distinct (Original, Karaoke MR) pairs from scratch via zero-mean FFT
    t1 = time.perf_counter()
    aligned_pairs: list[tuple[np.ndarray, np.ndarray, list[tuple[int, int]]]] = []
    report_rows: list[dict] = []
    for sid, kind_urls in song_items:
        if "original" not in kind_urls or "karaoke_mr" not in kind_urls:
            continue
        if kind_urls["original"] == kind_urls["karaoke_mr"]:
            report_rows.append({"song_id": sid, "status": "duplicate_url"})
            continue
        co = cqt_map.get((sid, "original"))
        cm = cqt_map.get((sid, "karaoke_mr"))
        if co is None or cm is None:
            continue
        res = align_song_pair_zeromean(
            co,
            cm,
            win_frames_25=win_frames,
            min_peak_z=args.min_peak_z,
            min_chunk_corr=args.min_chunk_corr,
        )
        if res is not None:
            aligned_pairs.append((co, cm, res["anchors"]))
            report_rows.append({
                "song_id": sid,
                "status": "kept",
                "peak_z": round(res["peak_z"], 3),
                "lag_s": round(res["lag_s"], 2),
                "semitone": res["semitone"],
                "good_chunks": res["good_chunks"],
                "total_chunks": res["total_chunks"],
            })
        else:
            report_rows.append({"song_id": sid, "status": "dropped_low_alignment"})

    SOURCE_CQT_CACHE.mkdir(parents=True, exist_ok=True)
    (SOURCE_CQT_CACHE / "alignment_report.json").write_text(json.dumps(report_rows, indent=2), encoding="utf-8")

    # Single-track self-supervised pool (all fetched non-eval DB tracks)
    all_tracks = list(cqt_map.values())
    print(
        f"Zero-mean FFT aligned {len(aligned_pairs)} distinct (Original, Karaoke MR) pairs "
        f"in {time.perf_counter()-t1:.1f}s | self-sup tracks={len(all_tracks)}",
        flush=True,
    )
    if len(aligned_pairs) < 4:
        raise RuntimeError(f"Only {len(aligned_pairs)} aligned pairs found; need at least 4 to train.")

    # 3. Load clean-license speech hard negatives (optional)
    talk_cqts: list[np.ndarray] = []
    if args.speech:
        talk_cqts = load_or_fetch_speech_cqts(
            fe, min_frames=win_frames + 10, speech_dir=args.speech_dir, workers=args.workers
        )
        print(f"Loaded {len(talk_cqts)} clean-license speech clips for hard negatives & chatter mix.", flush=True)

    # 4. Internal train/val split on aligned pairs (15% val, strictly song-disjoint)
    rng = np.random.default_rng(args.seed)
    perm = rng.permutation(len(aligned_pairs))
    n_val = max(2, min(40, len(aligned_pairs) // 7))
    val_pairs = [aligned_pairs[int(i)] for i in perm[:n_val]]
    train_pairs = [aligned_pairs[int(i)] for i in perm[n_val:]]

    torch.manual_seed(args.seed)
    model = CQTResNetPrecision(base_c=32).to(device)
    print(
        f"\nTraining CQT-ResNet-P from scratch ({count_params(model)/1e6:.2f}M params, window={args.window_s:.1f}s):\n"
        f"  train_pairs={len(train_pairs)} | val_pairs={len(val_pairs)} | "
        f"self_sup_tracks={len(all_tracks)} | speech_clips={len(talk_cqts)}",
        flush=True,
    )

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=2e-3)
    criterion = ShingleContrastiveLoss(temperature=0.07)

    def _lr_at(step: int) -> float:
        if step <= args.warmup_steps:
            return args.lr * (step / max(1, args.warmup_steps))
        prog = (step - args.warmup_steps) / max(1, args.steps - args.warmup_steps)
        return args.lr * (0.02 + 0.98 * 0.5 * (1.0 + np.cos(np.pi * prog)))

    F_bins = all_tracks[0].shape[0]
    bs = args.batch_size
    n_pair_bs = min(int(round(bs * 0.65)), len(train_pairs))
    n_self_bs = min(bs - n_pair_bs, len(all_tracks))
    eff_bs = n_pair_bs + n_self_bs

    best_val = -1.0
    best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
    eval_every = max(1, min(250, args.steps // 5))
    use_amp = device.type == "cuda"
    amp_dtype = _select_amp_dtype(device)
    scaler = torch.amp.GradScaler("cuda", enabled=(use_amp and amp_dtype == torch.float16))

    model.train()
    t2 = time.perf_counter()
    for step in range(1, args.steps + 1):
        lr_now = _lr_at(step)
        for pg in opt.param_groups:
            pg["lr"] = lr_now

        x_ref = np.empty((eff_bs, 1, F_bins, win_frames), dtype=np.float32)
        x_qry = np.empty((eff_bs, 1, F_bins, win_frames), dtype=np.float32)

        # 65%: Locally-aligned (Original <-> Karaoke MR) pairs
        p_idxs = rng.choice(len(train_pairs), size=n_pair_bs, replace=False)
        for i, pi in enumerate(p_idxs):
            co, cm, anchors = train_pairs[int(pi)]
            to, tm = anchors[int(rng.integers(0, len(anchors)))]
            jitter = int(rng.integers(-8, 9))  # +-0.32s temporal jitter
            to_j = int(np.clip(to + jitter, 0, co.shape[1] - win_frames))
            if rng.random() < 0.5:
                x_ref[i, 0] = co[:, to_j : to_j + win_frames]
                x_qry[i, 0] = cm[:, tm : tm + win_frames]
            else:
                x_ref[i, 0] = cm[:, tm : tm + win_frames]
                x_qry[i, 0] = co[:, to_j : to_j + win_frames]

        # 35%: Self-supervised single-track pairs (preserves melody matching on quiet-MR passages)
        s_idxs = rng.choice(len(all_tracks), size=n_self_bs, replace=False)
        for j, si in enumerate(s_idxs):
            cqt = all_tracks[int(si)]
            T = cqt.shape[1]
            lo = min(100, max(0, T - win_frames - 1))
            hi = max(lo + 1, T - win_frames - 100)
            tr = int(rng.integers(lo, hi))
            tq = int(np.clip(tr + int(rng.integers(-10, 11)), 0, T - win_frames))
            x_ref[n_pair_bs + j, 0] = cqt[:, tr : tr + win_frames]
            x_qry[n_pair_bs + j, 0] = cqt[:, tq : tq + win_frames]

        t_ref_raw = torch.from_numpy(x_ref).to(device, non_blocking=True)
        t_qry_raw = torch.from_numpy(x_qry).to(device, non_blocking=True)

        t_neg_raw = None
        if talk_cqts:
            n_neg = 16
            x_neg = np.empty((n_neg, 1, F_bins, win_frames), dtype=np.float32)
            for k in range(n_neg):
                tc = talk_cqts[int(rng.integers(0, len(talk_cqts)))]
                ts = int(rng.integers(0, max(1, tc.shape[1] - win_frames)))
                x_neg[k, 0] = tc[:, ts : ts + win_frames]
            t_neg_raw = torch.from_numpy(x_neg).to(device, non_blocking=True)

        # Roll batch as donor vocal bank (different song per row)
        donor_bank = torch.roll(t_ref_raw, shifts=1, dims=0)
        t_ref = augment_db_to_live_cqt(t_ref_raw, apply_live_domain=False)
        t_qry = augment_db_to_live_cqt(
            t_qry_raw,
            vocal_donor_bank=donor_bank,
            talk_bank=t_neg_raw,
            max_shift_bins=12,
            apply_live_domain=True,
        )
        t_neg = cmvn_batch(t_neg_raw) if t_neg_raw is not None else None

        opt.zero_grad(set_to_none=True)
        with torch.autocast(device_type=device.type, dtype=amp_dtype, enabled=use_amp):
            z_ref = model(t_ref)
            z_qry = model(t_qry)
            z_neg = model(t_neg) if t_neg is not None else None
            loss = criterion(z_ref, z_qry, z_neg)
        scaler.scale(loss).backward()
        scaler.unscale_(opt)
        torch.nn.utils.clip_grad_norm_(model.parameters(), 2.0)
        scaler.step(opt)
        scaler.update()

        if step % eval_every == 0 or step == args.steps:
            val_top1, sp_auroc = eval_db_val(model, val_pairs, talk_cqts, win_frames, device)
            marker = ""
            if val_top1 >= best_val:
                best_val = val_top1
                best_state = {k: v.detach().cpu().clone() for k, v in model.state_dict().items()}
                marker = " *best*"
            sp_str = f" | sp_auroc={sp_auroc:.3f}" if not np.isnan(sp_auroc) else ""
            print(
                f"  step {step:4d}/{args.steps} | loss={loss.item():.4f} | "
                f"db_val_top1={val_top1*100:5.1f}%{sp_str} | lr={lr_now:.2e}{marker}",
                flush=True,
            )

    out_path = ROOT / "artifacts" / f"{args.tag}.pt"
    out_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(best_state, out_path)
    print(f"\nSaved {out_path} in {time.perf_counter()-t2:.1f}s (best db_val_top1={best_val*100:.1f}%)", flush=True)


if __name__ == "__main__":
    main()
