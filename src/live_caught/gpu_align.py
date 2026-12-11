"""GPU-batched Stage-2 alignment (FFT xcorr over 12 semitone shifts) with the same semantics as
`signals.align_multisignal_fft`, plus helpers to prefetch every alignment a tracker step will need.
"""

from __future__ import annotations

import numpy as np
import torch

from . import signals as _sig
from .signals import AlignmentScore, MultiSignalTrack

_SHIFTS = list(range(-6, 6))
_ZERO = AlignmentScore(0.0, 0.0, 0.0, 0.0, 0, 0.0, 0.0, 0.0, 0.0)


class CachedDB:
    """Delegating proxy whose `get_stage2_track` is memoised (stable objects, no repeated unpack)."""

    def __init__(self, db) -> None:
        self._db = db
        self._tracks: dict[int, MultiSignalTrack | None] = {}

    def get_stage2_track(self, aid: int):
        if aid not in self._tracks:
            self._tracks[aid] = self._db.get_stage2_track(aid)
        return self._tracks[aid]

    def __getattr__(self, name):
        return getattr(self._db, name)


def _pack(t: MultiSignalTrack) -> np.ndarray:
    t = _sig.stage2_view(t)
    return np.concatenate([t.bass_chroma, t.dlnco, t.onset_flux], axis=1).astype(np.float32)


class GpuAligner:
    def __init__(self, device: str = "cuda", max_group_bytes: int = 600 << 20) -> None:
        self.dev = device
        self._ref: dict[int, tuple[MultiSignalTrack, torch.Tensor]] = {}
        self._cache: dict[tuple, AlignmentScore] = {}
        self.fallbacks = 0
        self.hits = 0
        self.max_group_bytes = max_group_bytes
        idx = np.array([[(c - sh) % 12 for c in range(12)] for sh in _SHIFTS])
        self._idx = torch.from_numpy(idx).to(device)

    def _ref_t(self, r: MultiSignalTrack) -> torch.Tensor:
        e = self._ref.get(id(r))
        if e is None:
            e = (r, torch.from_numpy(_pack(r)).to(self.dev))
            self._ref[id(r)] = e
        return e[1]

    @staticmethod
    def window(Tq: int, Tr: int, fps: float, coarse: float | None, radius: float):
        if coarse is not None:
            c_idx = int(round(coarse * fps))
            rad = int(round(radius * fps))
            lo = max(0, c_idx - rad)
            hi = min(Tr - Tq, c_idx + rad)
            if hi <= lo:
                lo, hi = 0, Tr - Tq
        else:
            lo, hi = 0, Tr - Tq
        return lo, hi

    def prefetch(self, q: MultiSignalTrack, jobs: list[tuple[MultiSignalTrack, float | None, float]]) -> None:
        """Compute all (ref, coarse, radius) alignments for query q in batched GPU calls."""
        Tq = len(q.bass_chroma)
        qt = torch.from_numpy(_pack(q)).to(self.dev)
        todo: dict[int, list] = {}
        for r, coarse, radius in jobs:
            key = (id(q), id(r), coarse, radius)
            if key in self._cache:
                continue
            Tr = len(r.bass_chroma)
            if Tr < Tq + 2:
                self._cache[key] = _ZERO
                continue
            lo, hi = self.window(Tq, Tr, q.fps, coarse, radius)
            nfft = 1 << (hi - lo + Tq + Tq - 1).bit_length()
            todo.setdefault(nfft, []).append((key, r, lo, hi))
        for nfft, items in todo.items():
            per = max(1, self.max_group_bytes // (nfft * 28 * 4 * 6))
            for s in range(0, len(items), per):
                self._run(qt, Tq, q.fps, nfft, items[s : s + per])

    def _run(self, qt, Tq, fps, nfft, items) -> None:
        dev = self.dev
        J = len(items)
        lmax = max(hi - lo + 1 for _, _, lo, hi in items)
        win = torch.zeros(J, nfft, 28, device=dev)
        nl = torch.empty(J, dtype=torch.long, device=dev)
        for j, (_, r, lo, hi) in enumerate(items):
            seg = self._ref_t(r)[lo : hi + Tq]
            win[j, : seg.shape[0]] = seg
            nl[j] = hi - lo + 1
        Fq = torch.fft.rfft(qt, n=nfft, dim=0)  # (F,28)
        Fr = torch.fft.rfft(win, dim=1)  # (J,F,28)
        del win
        S = len(_SHIFTS)

        def grid12(sl):
            fq = Fq[:, sl][:, self._idx]  # (F,S,12)
            cross = torch.einsum("jfc,fsc->jsf", Fr[:, :, sl], fq.conj())
            return torch.fft.irfft(cross, n=nfft, dim=-1)[..., :lmax] / Tq  # (J,S,L)

        bass = grid12(slice(0, 12))
        dl = grid12(slice(12, 24))
        cross_o = (Fr[:, :, 24:28] * Fq[None, :, 24:28].conj()).sum(-1)
        onset = torch.fft.irfft(cross_o, n=nfft, dim=-1)[:, :lmax] / (Tq * 4)  # (J,L)
        ar = torch.arange(lmax, device=dev)
        valid = ar[None, :] < nl[:, None]  # (J,L)
        v3 = valid[:, None, :]

        def z(a, v, cnt):
            m = (a * v).sum(dim=tuple(range(1, a.dim())), keepdim=True) / cnt
            d = (a - m) * v
            sd = (d * d).sum(dim=tuple(range(1, a.dim())), keepdim=True).div(cnt).sqrt()
            return (a - m) / (sd + 1e-5)

        cnt12 = (nl * S).double().float().view(J, 1, 1)
        zg = 0.45 * z(bass, v3, cnt12) + 0.35 * z(dl, v3, cnt12)
        zo = z(onset, valid, nl.float().view(J, 1))
        zg = zg + 0.20 * zo[:, None, :]
        zg = zg.masked_fill(~v3, float("-inf"))
        flat = zg.reshape(J, -1).argmax(dim=1)
        si = flat // lmax
        li = flat % lmax
        ji = torch.arange(J, device=dev)
        out = torch.stack(
            [zg[ji, si, li], bass[ji, si, li], dl[ji, si, li], onset[ji, li], si.float(), li.float()], dim=1
        ).cpu().numpy()
        for (key, _r, lo, _hi), row in zip(items, out):
            pz, b_c, d_c, o_c, s_i, l_i = (float(x) for x in row)
            raw = 0.45 * b_c + 0.35 * d_c + 0.20 * max(0.0, o_c)
            self._cache[key] = AlignmentScore(
                combined_score=raw,
                peak_zscore=pz,
                raw_corr=raw,
                best_offset_s=float(lo + int(l_i)) / fps,
                best_semitone=-_SHIFTS[int(s_i)],
                bass_corr=b_c,
                cens_corr=0.0,
                dlnco_corr=d_c,
                onset_corr=o_c,
            )

    def clear(self) -> None:
        self._cache.clear()

    def align(self, qry, ref, coarse_offset_s=None, search_radius_s=8.0, z_weights=(0.45, 0.35, 0.20)):
        r = self._cache.get((id(qry), id(ref), coarse_offset_s, search_radius_s))
        if r is not None:
            self.hits += 1
            return r
        self.fallbacks += 1
        return _sig.align_multisignal_fft(qry, ref, coarse_offset_s, search_radius_s, z_weights)


def plan_step_jobs(tracker, q_sig, cands, db, uuid_to_aids, cfg, t_start):
    """Mirror Stage3StreamTracker.step job planning without mutating tracker state."""
    jobs = []
    act = tracker.active_song
    pred = None
    cands = list(cands)
    if act is not None:
        pred = act["offset_s"] + (t_start - act["last_t"])
        ra = db.get_stage2_track(act["aid"])
        if ra is None or pred > (ra.bass_chroma.shape[0] / ra.fps) + 4.0:
            act, pred = None, None
        elif act["song_id"] not in {c[0] for c in cands}:
            cands.append((act["song_id"], act["aid"], pred, 0.55))
    for u, aid, coarse, _ in cands:
        if act is not None and u == act["song_id"] and pred is not None:
            r = db.get_stage2_track(act["aid"])
            if r is not None:
                jobs.append((r, pred, cfg.slope1_search_radius_s))
        else:
            for a_i in uuid_to_aids.get(u, [aid]):
                r = db.get_stage2_track(a_i)
                if r is None:
                    continue
                jobs.append((r, coarse if a_i == aid else None, cfg.stage2_search_radius_s))
    return jobs
