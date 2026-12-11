"""Landmark (Shazam-style) audio fingerprint matcher: same recording at any time offset, rejects covers/live/remasters.

score = (hash matches voting for the single best time offset, +-1 frame) / min(#hashes of a, #hashes of b) -- called `ratio`.
"""
from __future__ import annotations

import subprocess
from pathlib import Path

import numpy as np
from scipy.ndimage import maximum_filter

SR, NFFT, HOP = 11025, 1024, 256
FAN, DTMIN, DTMAX = 6, 2, 100


def decode(path: Path) -> np.ndarray:
    p = subprocess.run(["ffmpeg", "-v", "error", "-i", str(path), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True, check=True)
    return np.frombuffer(p.stdout, dtype=np.float32)


def fingerprint(path: Path) -> tuple[np.ndarray, np.ndarray, float]:
    """-> (hashes int64, anchor frames int32, duration s)"""
    x = decode(path)
    dur = len(x) / SR
    win = np.hanning(NFFT).astype(np.float32)
    n = 1 + (len(x) - NFFT) // HOP
    if n < 50:
        return np.zeros(0, np.int64), np.zeros(0, np.int32), dur
    idx = np.arange(NFFT)[None, :] + HOP * np.arange(n)[:, None]
    S = np.abs(np.fft.rfft(x[idx] * win, axis=1)).astype(np.float32)[:, 8:400]  # ~80 Hz .. 4.3 kHz
    L = np.log1p(S * 20)
    L = L - L.mean(axis=0, keepdims=True) * 0  # keep absolute
    mx = maximum_filter(L, size=(21, 25))
    thr = np.percentile(L, 90)
    t, f = np.nonzero((L == mx) & (L > thr))
    o = np.argsort(t, kind="stable")
    t, f = t[o].astype(np.int64), f[o].astype(np.int64)
    hs, ts = [], []
    for k in range(1, FAN + 1):
        # pair each anchor with the k-th following peak
        if len(t) <= k:
            break
        dt = t[k:] - t[:-k]
        ok = (dt >= DTMIN) & (dt <= DTMAX)
        a_f, b_f = f[:-k][ok], f[k:][ok]
        h = (a_f << 20) | (b_f << 10) | dt[ok]
        hs.append(h); ts.append(t[:-k][ok])
    return np.concatenate(hs), np.concatenate(ts).astype(np.int32), dur


def score(fa, fb) -> dict:
    ha, ta, da = fa
    hb, tb, db = fb
    if len(ha) == 0 or len(hb) == 0:
        return dict(votes=0, ratio=0.0, offset_s=0.0)
    o = np.argsort(ha, kind="stable")
    ha_s, ta_s = ha[o], ta[o]
    lo = np.searchsorted(ha_s, hb, "left")
    hi = np.searchsorted(ha_s, hb, "right")
    cnt = hi - lo
    keep = cnt > 0
    if not keep.any():
        return dict(votes=0, ratio=0.0, offset_s=0.0)
    cnt, lo, tbk = cnt[keep], lo[keep], tb[keep]
    cnt = np.minimum(cnt, 8)  # tame degenerate hashes
    rep_b = np.repeat(tbk, cnt)
    base = np.repeat(lo, cnt)
    within = np.arange(cnt.sum()) - np.repeat(np.cumsum(cnt) - cnt, cnt)
    off = ta_s[base + within] - rep_b  # frames: a time - b time
    off = off - off.min()
    h = np.bincount(off)
    h3 = h + np.r_[h[1:], 0] + np.r_[0, h[:-1]]
    j = int(h3.argmax())
    votes = int(h3[j])
    return dict(votes=votes, ratio=votes / min(len(ha), len(hb)), offset_s=float((j + 0 + (0)) * HOP / SR))
