"""The CPU half of the stream timeline build: the real Stage3StreamTracker over precomputed GPU tables.

`gpu_batch` computes, for every 2 s step and context, the Stage-1 candidates, the Stage-2 query signal and every
alignment the tracker will ask for (candidate alignments, and the locked song around its slope-1 prediction).
`replay` runs one `Stage3StreamTracker` per context over those tables: the tracker's lock decisions are sequential,
so they stay here, and each `align_multisignal_fft` call it makes is answered from the recorded table.  A key that is
not in the table (a changed tracker config in a tuning run) falls back to the CPU aligner and is counted in `misses`.

Used by scripts/build_demo_timelines_fast.py (release timelines), scripts/build_tuning_cache.py and
live_caught.admin.tuning (tuning replays).
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np

from . import signals as _sig
from . import tracking
from .signals import AlignmentScore, MultiSignalTrack
from .tracking import Stage3StreamTracker, StreamTrackerConfig, finalize_stream_segments

HOP_S = 2.0
QFPS = 5.0
CTX = {8: 1, 16: 5, 24: 9}  # window seconds -> Stage-1 shingles voted
# The tracker overrides every stream timeline (release build and tuning replay) runs with.
PIPELINE_OVERRIDES = {"max_miss_streak": 8}
PICK_CTX = (8, 16, 24)  # contexts the timeline steps and segments come from; a shorter one (5 s) feeds `live` only
FINALIZE_CTX = 16


@dataclass(frozen=True)
class KeyedQ(MultiSignalTrack):
    """Query signal that carries its (step, ctx) so recorded alignments can be looked up."""

    key: tuple | None = None


class TrackDB:
    """Memoising proxy over ExternalVectorDB.get_stage2_track that remembers which aid each track object is."""

    def __init__(self, db) -> None:
        self._db = db
        self._tracks: dict[int, MultiSignalTrack | None] = {}
        self.aid_of: dict[int, int] = {}

    def get_stage2_track(self, aid: int):
        aid = int(aid)
        if aid not in self._tracks:
            t = self._db.get_stage2_track(aid)
            self._tracks[aid] = t
            if t is not None:
                self.aid_of[id(t)] = aid
        return self._tracks[aid]

    def __getattr__(self, name):
        return getattr(self._db, name)


class VodTables:
    """One VOD's tables: query signals {c: {"bass", "dlnco", "onset", "len"}}, `cands` and `align` columns
    (gpu_batch.vod_tables format)."""

    def __init__(self, n: int, q: dict, cands: dict, align: dict) -> None:
        self.n = n
        self.q = q
        uu = [str(u) for u in np.asarray(cands["uuids"]).tolist()]
        self.cands: dict[tuple[int, int], list] = {}
        for i, c, u, aid, off, s1 in zip(cands["i"].tolist(), cands["c"].tolist(), cands["u"].tolist(),
                                          cands["aid"].tolist(), cands["off"].tolist(), cands["s1"].tolist()):
            self.cands.setdefault((i, c), []).append((uu[u], aid, off, s1))
        self.align: dict[tuple, AlignmentScore] = {}
        sc, cr = align["score"].tolist(), align["corr"].tolist()
        for j, (i, c, aid, co, rad, semi) in enumerate(zip(align["i"].tolist(), align["c"].tolist(), align["aid"].tolist(),
                                                          align["coarse"].tolist(), align["radius"].tolist(),
                                                          align["semi"].tolist())):
            comb, pz, off = sc[j]
            b, dl, on = cr[j]
            self.align[(i, c, aid, None if co != co else co, rad)] = AlignmentScore(
                combined_score=comb, peak_zscore=pz, raw_corr=comb, best_offset_s=off, best_semitone=semi,
                bass_corr=b, cens_corr=0.0, dlnco_corr=dl, onset_corr=on)

    @staticmethod
    def split_q(Q: np.ndarray, ln: np.ndarray) -> dict:
        """(n, T, 28) bass|dlnco|onset -> the per-track dict of one context."""
        return {"bass": np.ascontiguousarray(Q[..., :12]), "dlnco": np.ascontiguousarray(Q[..., 12:24]),
                "onset": np.ascontiguousarray(Q[..., 24:]), "len": np.asarray(ln)}

    def get_q(self, i: int, c: int) -> KeyedQ:
        q = self.q[c]
        L = int(q["len"][i])
        b = q["bass"][i, :L]
        return KeyedQ(bass_chroma=b, cens_chroma=b, dlnco=q["dlnco"][i, :L], onset_flux=q["onset"][i, :L],
                      fps=QFPS, key=(i, c))

    def get_cands(self, i: int, c: int) -> list:
        return list(self.cands.get((i, c), []))


class ReplayAligner:
    """Drop-in for tracking.align_multisignal_fft: recorded alignment if the key matches, else CPU."""

    def __init__(self, table: dict, db: TrackDB) -> None:
        self.table = table
        self.db = db
        self.enabled = True
        self.hits = 0
        self.misses = 0

    def align(self, qry, ref, coarse_offset_s=None, search_radius_s=8.0, z_weights=(0.45, 0.35, 0.20)):
        if self.enabled:
            qk = getattr(qry, "key", None)
            aid = self.db.aid_of.get(id(ref))
            if qk is not None and aid is not None:
                r = self.table.get((qk[0], qk[1], aid, coarse_offset_s, search_radius_s))
                if r is not None:
                    self.hits += 1
                    return r
        self.misses += 1
        return _sig.align_multisignal_fft(
            MultiSignalTrack(np.ascontiguousarray(qry.bass_chroma), qry.cens_chroma, np.ascontiguousarray(qry.dlnco),
                             np.ascontiguousarray(qry.onset_flux), qry.fps),
            ref, coarse_offset_s, search_radius_s, z_weights)


def track_vod(
    n: int,
    get_q: Callable[[int, int], KeyedQ],
    get_cands: Callable[[int, int], list],
    db,
    uuid_to_aids: dict,
    cat,
    cfg: StreamTrackerConfig,
    ctxs: tuple[int, ...] = PICK_CTX,
    before_step: Callable | None = None,
    after_step: Callable | None = None,
    before_finalize: Callable | None = None,
    with_k: bool = True,
) -> dict:
    """The stream tracker loop: one tracker per context, the step from the shortest locked 8/16/24 s context (24 s
    when none is locked), `live` from the shortest locked context of all (5 s fast-lock first), then finalize.

    Returns {"segments", "steps", "live"} in the timeline JSON format (steps without p), plus "observations": every
    context's WindowObservation, for song_position."""
    ctxs = tuple(sorted(ctxs))
    trackers = {c: Stage3StreamTracker(db, uuid_to_aids, cat, cfg) for c in ctxs}
    chosen, steps, live, observations = [], [], [], []
    for i in range(n):
        t_start = i * HOP_S
        work = {c: (get_q(i, c), get_cands(i, c)) for c in ctxs}
        if before_step is not None:
            before_step(i, t_start, trackers, work)
        res = {}
        for c in ctxs:
            q_sig, cands = work[c]
            obs = trackers[c].step(t_start, t_start + c, q_sig, cands)
            res[c] = (obs, cands, trackers[c].active_song is not None and obs.tracked)
            observations.append(obs)
        if after_step is not None:
            after_step(i)
        pick = next((c for c in PICK_CTX if res[c][2]), None)
        c_use = pick or PICK_CTX[-1]
        obs, cands, locked = res[c_use]
        chosen.append(obs)
        c_live = next((c for c in ctxs if res[c][2]), c_use)
        act = trackers[c_live].active_song
        live.append({"t": round(t_start + c_live, 1), "s": act["song_id"] if (res[c_live][2] and act is not None) else None})
        st = {"t": i * HOP_S, "c": c_use, "n": not locked}
        if with_k:
            best: dict[str, float] = {}
            for u, _, _, s1v in cands:
                best[u] = max(best.get(u, -1e9), float(s1v))
            top = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:5]
            st["k"] = [{"s": u, "v": round(v, 3)} for u, v in top]
        steps.append(st)
    if before_finalize is not None:
        before_finalize()
    # finalize's windows are the 16 s step windows: obs.start_s = 2 i exactly
    segs = finalize_stream_segments(
        chosen, db, uuid_to_aids, cat, get_window_signal=lambda t_s: get_q(int(round(t_s / HOP_S)), FINALIZE_CTX),
        config=cfg,
    )
    return {
        "segments": [
            {"start_s": round(s.start_s, 1), "end_s": round(s.end_s, 1), "song_id": s.song_id,
             "confidence": round(float(s.score_mean), 3)}
            for s in segs
        ],
        "steps": steps,
        "live": live,
        "observations": observations,
    }


def replay(tables: VodTables, db: TrackDB, uuid_to_aids: dict, cat, cfg: StreamTrackerConfig,
           ctxs: tuple[int, ...] = PICK_CTX, with_k: bool = True) -> tuple[dict, dict]:
    """Run `track_vod` with the tracker's alignments answered from `tables.align`.

    Returns (timeline dict, {"hits", "misses"} of the step loop).  Finalize aligns on the CPU (its windows and
    whole-song searches are not in the table)."""
    al = ReplayAligner(tables.align, db)
    stats: dict = {}

    def _fin():
        stats["hits"], stats["misses"] = al.hits, al.misses
        al.enabled = False

    prev = tracking.align_multisignal_fft
    tracking.align_multisignal_fft = al.align  # trackers resolve this name at call time
    try:
        tl = track_vod(tables.n, tables.get_q, tables.get_cands, db, uuid_to_aids, cat, cfg, ctxs=ctxs,
                       before_finalize=_fin, with_k=with_k)
    finally:
        tracking.align_multisignal_fft = prev
    return tl, stats
