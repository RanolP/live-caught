"""Offline boundary refinement of a final timeline.

DB songs: the whole reference arrangement is cross-correlated (zero-mean bass chroma + DLNCO, onset flux, 12 keys)
against the VOD around the tracker's segment, then the per-frame similarity along the best diagonal is cut with a
max-subarray change-point (`best_change_interval`).  A segment whose interval is shorter than `min_song_s` is dropped,
and its time falls back to the singing state.

Unknown Song: the start and end are walked over a 25 fps CQT music-activity mask (energy plus bass, treble or
tonal spread), bridging gaps shorter than 0.5 s, within bounds set by the neighbouring pieces.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

from . import range_eval as R
from .signals import MultiSignalTrack, zero_mean_rows

W_BASS, W_DLNCO, W_ONSET = 0.45, 0.40, 0.15
CHANGE_THR = 0.10
SNAP_ANCHORS_S = (5, 15, 25, 35)  # start-net anchors after the coarse start
SNAP_EARLIER_S, SNAP_LATER_S, SNAP_WINDOW_S = 45.0, 30.0, 60.0
SNAP_SCALE_S = 1.0
SNAP_SMOOTH = 13  # frames
SNAP_MIN_SONG_S = 10.0


@dataclass(frozen=True)
class SongFit:
    start_s: float
    end_s: float
    score: float  # best full-song xcorr value
    aid: int
    ref_s: float = 0.0  # VOD time at which the reference's own audio starts


def best_change_interval(sim: np.ndarray, thr: float = CHANGE_THR) -> tuple[int, int, float]:
    """Max-subarray (Kadane) of sim - thr -> (begin, end exclusive, sum).  (0, 0, 0.0) when nothing is above thr."""
    best, b_s, b_e = 0.0, 0, 0
    cur, c_s = 0.0, 0
    for i, v in enumerate(np.asarray(sim, dtype=np.float64) - thr):
        if cur <= 0.0:
            cur, c_s = 0.0, i
        cur += v
        if cur > best:
            best, b_s, b_e = cur, c_s, i + 1
    return b_s, b_e, float(best)


def full_song_align(q: MultiSignalTrack, r: MultiSignalTrack, t_lo: float, t_hi: float,
                    prev_end_s: float = 0.0, next_start_s: float = 1e9) -> tuple[float, int, float, int, int]:
    """Place the whole reference r on the VOD track q so that it overlaps [t_lo, t_hi].

    Returns (t0 = VOD time of reference frame 0, key roll k, score, q0, q1) where [q0, q1) is the VOD frame window
    the reference may cover (bounded by the neighbouring pieces)."""
    fps = q.fps
    Tr, Tq = len(r.bass_chroma), len(q.bass_chroma)
    q0 = max(0, int(round(prev_end_s * fps)), int(round(t_lo * fps)) - Tr)
    q1 = min(Tq, int(round(next_start_s * fps)), int(round(t_hi * fps)) + Tr)
    nq = q1 - q0
    if nq < 10 or Tr < 10:
        return 0.0, 0, 0.0, q0, q1
    qb, qd, qo = zero_mean_rows(q.bass_chroma[q0:q1]), zero_mean_rows(q.dlnco[q0:q1]), q.onset_flux[q0:q1]
    rb, rd, ro = zero_mean_rows(r.bass_chroma), zero_mean_rows(r.dlnco), r.onset_flux
    nfft = 1 << (nq + Tr - 1).bit_length()
    Fqb, Fqd, Fqo = (np.fft.rfft(x, n=nfft, axis=0) for x in (qb, qd, qo))
    Frb, Frd, Fro = (np.fft.rfft(x, n=nfft, axis=0) for x in (rb, rd, ro))
    on_c = np.fft.irfft((Fqo * np.conj(Fro)).sum(axis=1), n=nfft) / float(qo.shape[1])
    lo_l = max(-(Tr - 1), int(round(t_lo * fps)) - Tr - q0)
    hi_l = min(nq - 1, int(round(t_hi * fps)) - q0)
    if hi_l < lo_l:
        return 0.0, 0, 0.0, q0, q1
    lags = np.arange(lo_l, hi_l + 1)
    idx = lags % nfft
    best = (-np.inf, 0, 0)
    for k in range(-6, 6):
        cb = np.fft.irfft((np.roll(Fqb, k, axis=1) * np.conj(Frb)).sum(axis=1), n=nfft)
        cd = np.fft.irfft((np.roll(Fqd, k, axis=1) * np.conj(Frd)).sum(axis=1), n=nfft)
        tot = (W_BASS * cb + W_DLNCO * cd + W_ONSET * on_c)[idx]
        j = int(np.argmax(tot))
        if tot[j] > best[0]:
            best = (float(tot[j]), int(lags[j]), k)
    score, lag, k = best
    return (q0 + lag) / fps, k, score, q0, q1


def diagonal_similarity(q: MultiSignalTrack, r: MultiSignalTrack, i0: int, k: int, qs: int, qe: int) -> np.ndarray:
    """Per-frame similarity of VOD frames [qs, qe) with reference frames [qs - i0, ...) in key roll k."""
    rs = qs - i0
    n = min(qe - qs, len(r.bass_chroma) - rs)
    if n <= 0 or rs < 0:
        return np.zeros(0, dtype=np.float32)
    sl_q, sl_r = slice(qs, qs + n), slice(rs, rs + n)
    qb = zero_mean_rows(np.roll(q.bass_chroma[sl_q], k, axis=1))
    qd = zero_mean_rows(np.roll(q.dlnco[sl_q], k, axis=1))
    sb = (qb * zero_mean_rows(r.bass_chroma[sl_r])).sum(axis=1)
    sd = (qd * zero_mean_rows(r.dlnco[sl_r])).sum(axis=1)
    so = (q.onset_flux[sl_q] * r.onset_flux[sl_r]).mean(axis=1)
    return (W_BASS * sb + W_DLNCO * sd + W_ONSET * so).astype(np.float32)


def fit_song(q: MultiSignalTrack, refs: dict[int, MultiSignalTrack], start_s: float, end_s: float,
             prev_end_s: float, next_start_s: float, thr: float = CHANGE_THR) -> SongFit | None:
    """Best arrangement's change-point interval for a DB-song piece, or None if no arrangement aligns."""
    fps = q.fps
    best: tuple[float, SongFit] | None = None
    for aid, r in refs.items():
        if r is None:
            continue
        t0, k, score, q0, q1 = full_song_align(q, r, start_s, end_s, prev_end_s, next_start_s)
        if score <= 0.0:
            continue
        i0 = int(round(t0 * fps))
        qs = max(q0, i0)
        sim = diagonal_similarity(q, r, i0, k, qs, q1)
        bs, be, _ = best_change_interval(sim, thr)
        fit = SongFit(round((qs + bs) / fps, 1), round((qs + be) / fps, 1), score, aid,
                      t0 + float(np.argmax(np.abs(r.onset_flux).sum(axis=1) > 0)) / fps)
        if best is None or score > best[0]:
            best = (score, fit)
    return None if best is None else best[1]


def activity_signals(cqt: np.ndarray, smooth: int = 10) -> tuple[np.ndarray, ...]:
    """(e_all, e_bass, e_high, tonal) per 25 fps frame, boxcar-smoothed over `smooth` frames."""
    x = np.maximum(0.0, np.asarray(cqt, dtype=np.float32))
    k = np.ones(smooth, dtype=np.float32) / smooth
    sm = lambda v: np.convolve(v, k, mode="same")  # noqa: E731
    return sm(x.mean(axis=0)), sm(x[:48].mean(axis=0)), sm(x[72:].mean(axis=0)), sm(x.std(axis=0))


def refine_unknown(sig: tuple[np.ndarray, ...], start_s: float, end_s: float, prev_end_s: float,
                   next_start_s: float, fps: float = 25.0) -> tuple[float, float]:
    """Walk an Unknown Song piece's edges over the music-activity mask."""
    e_all, e_bass, e_high, tonal = sig
    T = len(e_all)
    i0, i1 = int(round(start_s * fps)), min(T - 1, int(round(end_s * fps)))
    if i1 <= i0 + 25:
        return start_s, end_s
    thr_sil = min(0.45, max(0.18, 0.10 * float(np.median(e_all[i0:i1]))))
    active = (e_all >= thr_sil) & ((e_bass >= 0.35) | (e_high >= 0.35) | (tonal >= 0.55))
    min_i = max(0, int(round(prev_end_s * fps)), i0 - int(55 * fps))
    max_i = min(T - 1, int(round(next_start_s * fps)), i1 + int(35 * fps))
    gap = int(0.5 * fps)

    def walk(i: int, step: int, stop: int) -> int:
        """From an active frame i, extend in direction step over silences shorter than gap; last active frame."""
        last, j = i, i + step
        while (j - stop) * step <= 0:
            if active[j]:
                last = j
            elif abs(j - last) > gap:
                break
            j += step
        return last

    def first_active(i: int, step: int, stop: int) -> int | None:
        j = i
        while (j - stop) * step <= 0:
            if active[j]:
                return j
            j += step
        return None

    if active[i0]:
        s = walk(i0, -1, min_i)
    else:
        f = first_active(i0, 1, i1)
        s = i0 if f is None else f
    if active[i1]:
        e = walk(i1, 1, max_i)
    else:
        f = first_active(i1, -1, s)
        e = i1 if f is None else f
    if e <= s:
        return start_s, end_s
    return round(s / fps, 1), round((e + 1) / fps, 1)


def snap_starts(ranges: list[R.Range], ref_s: dict[tuple[str, float], float], cqt: np.ndarray, nets: list, fps: float = 25.0) -> list[R.Range]:
    """Move each song's start to the backing-track start the start nets (live_caught.start_net) find.

    The nets' frame probabilities, averaged over nets and anchors, decide an Unknown Song's start alone. For an
    aligned DB song they are weighted by a prior: half uniform, half Laplace around the change-point and the reference's start.  A start never crosses the
    song before it; a DB song may take over Unknown time that directly precedes it."""
    from .start_net import T, start_probs

    out: list[R.Range] = []
    for r in sorted(ranges, key=lambda x: x.start):
        prev = out[-1] if out else None
        lead_in = prev is not None and prev.label == R.UNKNOWN and r.label != R.UNKNOWN and r.start - prev.end < 2.0
        lo_s = 0.0 if prev is None else prev.start if lead_in else prev.end
        hi_s = min(r.end - SNAP_MIN_SONG_S, r.start + SNAP_LATER_S)
        lo_s = max(lo_s, r.start - SNAP_EARLIER_S)
        a, b = int(np.ceil(lo_s * fps)), int(hi_s * fps)
        if b <= a:
            out.append(r)
            continue
        acc = np.zeros(b - a)
        for off in SNAP_ANCHORS_S:
            if r.start + off >= r.end:
                continue
            for net in nets:
                first, p = start_probs(net, cqt, int((r.start + off) * fps))
                i, j = max(a, first), min(b, first + T)
                if j > i:
                    acc[i - a:j - a] += p[i - first:j - first]
        t = np.arange(a, b) / fps
        acc = np.convolve(acc, np.ones(SNAP_SMOOTH))[SNAP_SMOOTH // 2:][:b - a]
        prior = np.ones(b - a)
        if (r.label, r.start) in ref_s:
            centres = (r.start, ref_s[r.label, r.start])
            prior = 0.5 / SNAP_WINDOW_S + sum(0.25 * np.exp(-np.abs(t - c) / SNAP_SCALE_S) / (2 * SNAP_SCALE_S) for c in centres)
        start = r.start if acc.sum() <= 0 else round(float(t[np.argmax(acc * prior)]), 1)
        if lead_in:
            out[-1] = R.Range(prev.start, min(prev.end, start), prev.label)
            if out[-1].end - out[-1].start < SNAP_MIN_SONG_S:
                out.pop()
        out.append(R.Range(start, r.end, r.label))
    return out


def refine_timeline(tl: dict, dur: float, q: MultiSignalTrack, cqt: np.ndarray, db, uuid_to_aids: dict,
                    min_song_s: float = 10.0, start_nets: list | None = None) -> tuple[list[R.Range], list[dict]]:
    """Refined ranges for a timeline (segments + per-step singing state p) and the refined segments.

    start_nets (live_caught.start_net) snap every song start to its backing track's start."""
    pieces = [r for r in R.final_timeline(tl, dur) if R.label_class(r.label) == "song"]
    segs = sorted(tl["segments"], key=lambda s: s["start_s"])
    new_segs: list[dict] = []
    ref_s: dict[tuple[str, float], float] = {}
    prev_end = 0.0
    for s in segs:
        # neighbours: the other DB songs just before and after this segment in the coarse timeline.  Unknown Song
        # pieces do not bound it (a late-locked song's own leading singing is Unknown); the Unknown pass below
        # re-walks whatever Unknown time the refined songs leave.
        before = [p for p in pieces if p.end <= s["start_s"] + 1e-6 and p.label != s["song_id"]]
        after = [p for p in pieces if p.start >= s["end_s"] - 1e-6 and p.label != s["song_id"]]
        lo = max([prev_end] + [p.end for p in before[-1:]])
        hi = min([dur] + [p.start for p in after[:1]])
        refs = {a: db.get_stage2_track(a) for a in uuid_to_aids.get(s["song_id"], [])}
        fit = fit_song(q, refs, s["start_s"], s["end_s"], lo, hi)
        if fit is None or fit.end_s - fit.start_s < min_song_s:
            continue  # dropped: its time falls back to the singing state
        st = max(lo, fit.start_s)
        en = max(st + 1.0, min(hi, fit.end_s))
        new_segs.append(s | {"start_s": round(st, 1), "end_s": round(en, 1)})
        ref_s[s["song_id"], round(st, 1)] = fit.ref_s
        prev_end = en
    rs = R.final_timeline(tl | {"segments": new_segs}, dur)
    sig = activity_signals(cqt)
    out: list[R.Range] = []
    for i, r in enumerate(rs):
        if r.label != R.UNKNOWN:
            out.append(R.Range(r.start, r.end, r.label))
            continue
        prev_e = max((x.end for x in out if x.label != R.NOT_SINGING), default=0.0)
        nxt = next((x.start for x in rs[i + 1 :] if x.label != R.NOT_SINGING), dur)
        a, b = refine_unknown(sig, r.start, r.end, prev_e, nxt)
        if start_nets:
            a = max(prev_e, r.start)  # the nets find the start; the activity walk runs on over talk
        out.append(R.Range(a, min(b, dur), r.label))
    # an extended Unknown piece eats into its Not Singing neighbours; re-cover the timeline
    out = sorted(out, key=lambda x: x.start)
    keep = [x for x in out if x.label != R.NOT_SINGING]
    if start_nets:
        keep = snap_starts(R.merge_adjacent(keep), ref_s, cqt, start_nets)
    return R.fill_gaps(R.merge_adjacent(keep), dur), new_segs
