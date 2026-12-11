"""Stage-1 model tuning: replay the Stage-3 stream tracker with changed `StreamTrackerConfig` values over the
LiveSingRangeEval dev split and score the result (docs/backstage-admin.md).

Nothing is re-encoded.  `scripts/build_tuning_cache.py` (GPU, once per VOD) runs the production pipeline of
`scripts/build_demo_timelines_fast.py` and stores, per VOD, in `data/tuning_cache/<video_id>/`:

  meta.json             n steps, duration, DB/works sha256, uuid_to_aids, original cost
  p.npy                 (n,) singing probability per step
  q{c}_{bass,dlnco,onset}.npy, q{c}_len.npy
                        Stage-2 query signals of the c-second window at every step (c = 8, 16, 24)
  cands.npz             Stage-1 candidates (uuid, aid, coarse offset, s1) per (step, c)
  align.npz             every Stage-2 alignment the production run computed in the loop, keyed by
                        (step, c, aid, coarse offset, search radius)
  timeline.json         the production timeline (reference for parity)

A run replays `track_vod` (the same loop the cache builder ran) per VOD: Stage-1 candidates and query signals
come from the cache, alignments are looked up by key and only the ones a changed tracker state asks for (or a
changed search radius) are computed on the CPU.  Runs live in `artifacts/tuning_runs/<run_id>/`
(params.json, status, scores.json, timelines/<video_id>.json, log).  Only the dev split is ever used.
"""

from __future__ import annotations

import dataclasses
import datetime as _dt
import hashlib
import json
import os
import re
import secrets
import subprocess
import sys
import time
import traceback
from dataclasses import dataclass, replace
from pathlib import Path
from typing import Callable

import numpy as np

from .. import range_eval as R
from .. import signals as _sig
from .. import tracking
from ..signals import AlignmentScore, MultiSignalTrack
from ..tracking import Stage3StreamTracker, StreamTrackerConfig, finalize_stream_segments

ROOT = Path(__file__).resolve().parents[3]
# LIVE_CAUGHT_TUNING_{DB,WORKS,CACHE} point a tuning session at a DB build other than the release.
CACHE_DIR = Path(os.environ.get("LIVE_CAUGHT_TUNING_CACHE") or ROOT / "data" / "tuning_cache")
RUNS_DIR = ROOT / "artifacts" / "tuning_runs"
GT_DIR = ROOT / "eval" / "live_sing_range"
RELEASE_DB_PATH = ROOT / "artifacts" / "release" / "live_caught_music_db_v0.5.0.lcvdb.npz"
DB_PATH = Path(os.environ.get("LIVE_CAUGHT_TUNING_DB") or RELEASE_DB_PATH)
WORKS_PATH = Path(os.environ.get("LIVE_CAUGHT_TUNING_WORKS") or ROOT / "artifacts" / "release" / "catalog_works_v0.5.0.jsonl")

FPS = 25.0
HOP_S = 2.0
HOP_F = 50
CTX = {8: 1, 16: 5, 24: 9}  # window seconds -> Stage-1 shingles voted
CACHE_VERSION = 1
# The production timelines (build_demo_timelines_fast.py) run the tracker with these overrides.
PIPELINE_OVERRIDES = {"max_miss_streak": 8}
MIN_STATE_S = 10.0
_RUN_ID = re.compile(r"^[0-9]{8}-[0-9]{6}-[0-9a-f]{6}$")


# --------------------------------------------------------------------------- parameters


def base_config() -> StreamTrackerConfig:
    return replace(StreamTrackerConfig(), **PIPELINE_OVERRIDES)


def list_params() -> dict:
    """{field: {"default": v, "type": "float"|"int"}}; default = the value the production pipeline runs."""
    base = base_config()
    out = {}
    for f in dataclasses.fields(StreamTrackerConfig):
        v = getattr(base, f.name)
        out[f.name] = {"default": v, "type": "int" if isinstance(v, int) else "float"}
    return out


def make_config(params: dict | None) -> tuple[StreamTrackerConfig, dict]:
    """Validated config and the diff vs. defaults ({field: value} of changed fields only)."""
    spec = list_params()
    vals = {}
    for k, v in (params or {}).items():
        if k not in spec:
            raise ValueError(f"unknown parameter {k!r}")
        if isinstance(v, bool) or not isinstance(v, (int, float, str)):
            raise ValueError(f"parameter {k!r} must be a number")
        try:
            fv = float(v)
        except ValueError:
            raise ValueError(f"parameter {k!r} must be a number") from None
        if not np.isfinite(fv):
            raise ValueError(f"parameter {k!r} must be finite")
        if spec[k]["type"] == "int":
            if fv != int(fv):
                raise ValueError(f"parameter {k!r} must be an integer")
            vals[k] = int(fv)
        else:
            vals[k] = fv
    cfg = replace(base_config(), **vals)
    diff = {k: v for k, v in vals.items() if v != spec[k]["default"]}
    return cfg, diff


# --------------------------------------------------------------------------- shared tracker loop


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


def track_vod(
    n: int,
    get_q: Callable[[int, int], KeyedQ],
    get_cands: Callable[[int, int], list],
    db,
    uuid_to_aids: dict,
    cat,
    cfg: StreamTrackerConfig,
    before_step: Callable | None = None,
    after_step: Callable | None = None,
    before_finalize: Callable | None = None,
    with_k: bool = True,
) -> dict:
    """The tracker loop of build_demo_timelines_fast.py (3 contexts, pick 8/16/24, live labels, finalize).

    Returns {"segments", "steps", "live"} in the timeline JSON format (steps without p)."""
    trackers = {c: Stage3StreamTracker(db, uuid_to_aids, cat, cfg) for c in CTX}
    chosen, steps, live = [], [], []
    for i in range(n):
        t_start = i * HOP_S
        work = {c: (get_q(i, c), get_cands(i, c)) for c in CTX}
        if before_step is not None:
            before_step(i, t_start, trackers, work)
        res = {}
        for c in CTX:
            q_sig, cands = work[c]
            obs = trackers[c].step(t_start, t_start + c, q_sig, cands)
            res[c] = (obs, cands, trackers[c].active_song is not None and obs.tracked)
        if after_step is not None:
            after_step(i)
        pick = next((c for c in (8, 16, 24) if res[c][2]), None)
        c_use = pick or 24
        obs, cands, locked = res[c_use]
        chosen.append(obs)
        act = trackers[c_use].active_song
        live.append({"t": round(t_start + c_use, 1), "s": act["song_id"] if (locked and act is not None) else None})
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
    # same windows as finalize(full_cqt=..., ctx_s=16): obs.start_s = 2 i exactly
    segs = finalize_stream_segments(
        chosen, db, uuid_to_aids, cat, get_window_signal=lambda t_s: get_q(int(round(t_s / HOP_S)), 16), config=cfg
    )
    return {
        "segments": [
            {"start_s": round(s.start_s, 1), "end_s": round(s.end_s, 1), "song_id": s.song_id,
             "confidence": round(float(s.score_mean), 3)}
            for s in segs
        ],
        "steps": steps,
        "live": live,
    }


# --------------------------------------------------------------------------- cache


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


class CacheWriter:
    """Used by scripts/build_tuning_cache.py while it runs the production loop."""

    def __init__(self, out: Path, n: int) -> None:
        self.out = out
        out.mkdir(parents=True, exist_ok=True)
        self.n = n
        self.q = {}
        for c in CTX:
            T = int(c * FPS) // 5
            self.q[c] = {
                "bass": np.lib.format.open_memmap(out / f"q{c}_bass.npy", "w+", np.float32, (n, T, 12)),
                "dlnco": np.lib.format.open_memmap(out / f"q{c}_dlnco.npy", "w+", np.float32, (n, T, 12)),
                "onset": np.lib.format.open_memmap(out / f"q{c}_onset.npy", "w+", np.float32, (n, T, 4)),
                "len": np.zeros(n, np.int32),
            }
        self.cands: list[tuple] = []  # (i, c, uuid, aid, off, s1)
        self.align: list[tuple] = []  # (i, c, aid, coarse|nan, radius, comb, pz, off, semi, bass, dlnco, onset)

    def put_q(self, i: int, c: int, sig: MultiSignalTrack) -> None:
        q = self.q[c]
        L = len(sig.bass_chroma)
        q["bass"][i, :L] = sig.bass_chroma
        q["dlnco"][i, :L] = sig.dlnco
        q["onset"][i, :L] = sig.onset_flux
        q["len"][i] = L

    def put_cands(self, i: int, c: int, cands: list) -> None:
        for u, aid, off, s1 in cands:
            self.cands.append((i, c, u, int(aid), float(off), float(s1)))

    def put_align(self, i: int, c: int, aid: int, coarse, radius: float, a: AlignmentScore) -> None:
        self.align.append((i, c, aid, np.nan if coarse is None else float(coarse), float(radius),
                           a.combined_score, a.peak_zscore, a.best_offset_s, a.best_semitone,
                           a.bass_corr, a.dlnco_corr, a.onset_corr))

    def finish(self, meta: dict, timeline: dict) -> None:
        for c, q in self.q.items():
            for k in ("bass", "dlnco", "onset"):
                q[k].flush()
            np.save(self.out / f"q{c}_len.npy", q["len"])
        uu = sorted({x[2] for x in self.cands})
        ui = {u: j for j, u in enumerate(uu)}
        cd = self.cands
        np.savez(
            self.out / "cands.npz",
            uuids=np.array(uu),
            i=np.array([x[0] for x in cd], np.int32), c=np.array([x[1] for x in cd], np.int8),
            u=np.array([ui[x[2]] for x in cd], np.int32), aid=np.array([x[3] for x in cd], np.int32),
            off=np.array([x[4] for x in cd], np.float64), s1=np.array([x[5] for x in cd], np.float64),
        )
        al = np.array(self.align, dtype=np.float64).reshape(-1, 12)
        np.savez(
            self.out / "align.npz",
            i=al[:, 0].astype(np.int32), c=al[:, 1].astype(np.int8), aid=al[:, 2].astype(np.int32),
            coarse=al[:, 3], radius=al[:, 4], score=al[:, 5:8], semi=al[:, 8].astype(np.int8), corr=al[:, 9:12],
        )
        (self.out / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, separators=(",", ":")),
                                                encoding="utf-8")
        meta = dict(meta, version=CACHE_VERSION, n=self.n, n_align=len(self.align), n_cands=len(self.cands))
        # meta.json last: its presence marks a complete cache
        (self.out / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")


class VodCache:
    def __init__(self, d: Path) -> None:
        self.dir = d
        self.meta = json.loads((d / "meta.json").read_text(encoding="utf-8"))
        if self.meta.get("version") != CACHE_VERSION:
            raise ValueError(f"{d}: cache version {self.meta.get('version')} != {CACHE_VERSION}; rebuild it")
        self.n = int(self.meta["n"])
        self.p = np.load(d / "p.npy")
        self.q = {
            c: {k: np.load(d / f"q{c}_{k}.npy", mmap_mode="r") for k in ("bass", "dlnco", "onset")}
            | {"len": np.load(d / f"q{c}_len.npy")}
            for c in CTX
        }
        z = np.load(d / "cands.npz")
        uu = z["uuids"].tolist()
        self.cands: dict[tuple[int, int], list] = {}
        for i, c, u, aid, off, s1 in zip(z["i"].tolist(), z["c"].tolist(), z["u"].tolist(), z["aid"].tolist(),
                                          z["off"].tolist(), z["s1"].tolist()):
            self.cands.setdefault((i, c), []).append((uu[u], aid, off, s1))
        a = np.load(d / "align.npz")
        self.align: dict[tuple, AlignmentScore] = {}
        sc, cr = a["score"].tolist(), a["corr"].tolist()
        for j, (i, c, aid, co, rad, semi) in enumerate(zip(a["i"].tolist(), a["c"].tolist(), a["aid"].tolist(),
                                                          a["coarse"].tolist(), a["radius"].tolist(),
                                                          a["semi"].tolist())):
            comb, pz, off = sc[j]
            b, dl, on = cr[j]
            self.align[(i, c, aid, None if co != co else co, rad)] = AlignmentScore(
                combined_score=comb, peak_zscore=pz, raw_corr=comb, best_offset_s=off, best_semitone=semi,
                bass_corr=b, cens_corr=0.0, dlnco_corr=dl, onset_corr=on)

    def get_q(self, i: int, c: int) -> KeyedQ:
        q = self.q[c]
        L = int(q["len"][i])
        b = q["bass"][i, :L]
        return KeyedQ(bass_chroma=b, cens_chroma=b, dlnco=q["dlnco"][i, :L], onset_flux=q["onset"][i, :L],
                      fps=5.0, key=(i, c))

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


_DB_STATE: dict = {}


def _load_db():
    """(ExternalVectorDB, SongCatalog, db song ids) loaded once per process."""
    if not _DB_STATE:
        from ..catalog import SongCatalog
        from ..vectordb import ExternalVectorDB

        _DB_STATE["db"] = ExternalVectorDB.load(DB_PATH)
        _DB_STATE["cat"] = SongCatalog.load(WORKS_PATH)
        z = np.load(DB_PATH, allow_pickle=True)
        _DB_STATE["ids"] = {str(s) for s in z["song_ids"].tolist()}
    return _DB_STATE["db"], _DB_STATE["cat"], _DB_STATE["ids"]


def replay_vod(cache_dir: Path, cfg: StreamTrackerConfig, db=None, cat=None, with_k: bool = False) -> tuple[dict, dict]:
    """Replay the tracker for one cached VOD.  Returns (timeline JSON, stats)."""
    t0 = time.perf_counter()
    vc = VodCache(cache_dir)
    if db is None or cat is None:
        db, cat, _ = _load_db()
    tdb = TrackDB(db)
    uuid_to_aids = {u: list(a) for u, a in vc.meta["uuid_to_aids"].items()}
    al = ReplayAligner(vc.align, tdb)
    t_load = time.perf_counter() - t0
    prev = tracking.align_multisignal_fft
    tracking.align_multisignal_fft = al.align  # trackers resolve this name at call time
    try:
        def _fin():
            al.enabled = False  # production finalize ran on the CPU aligner (GPU cache already cleared)

        tl = track_vod(vc.n, vc.get_q, vc.get_cands, tdb, uuid_to_aids, cat, cfg, before_finalize=_fin, with_k=with_k)
    finally:
        tracking.align_multisignal_fft = prev
    for k, st in enumerate(tl["steps"]):
        st["p"] = round(float(vc.p[k]), 3)
    m = vc.meta
    out = {"video_id": m["video_id"], "duration_s": m.get("duration_s"), "hop_s": HOP_S, "model": m.get("model")}
    out |= tl
    out["cost"] = m.get("cost")  # cost of the production run the cache came from (replay cost is in stats)
    stats = {"load_s": round(t_load, 2), "wall_s": round(time.perf_counter() - t0, 2), "align_hits": al.hits,
             "align_misses": al.misses}
    return out, stats


# --------------------------------------------------------------------------- scoring (= eval_live_sing_range.py)


def dev_gt(split: str = "dev") -> list[dict]:
    if split != "dev":
        raise ValueError("tuning uses the dev split only (test is scored once with thresholds fixed on dev)")
    out = []
    for p in sorted(GT_DIR.glob("*.json")):
        if p.name == "dev_candidates.json":
            continue
        gt = R.load_gt(p)
        if gt.get("split") == "dev":
            out.append(gt)
    return out


def _conf_summary(c: dict) -> dict:
    cells, wrong = c["cells"], c["wrong_id"]
    s_row = sum(cells[("song", b)] for b in R.CLASSES) + wrong
    nots = sum(cells[(a, "song")] for a in (R.UNKNOWN, R.NOT_SINGING))
    pred_song = sum(cells[(a, "song")] for a in R.CLASSES) + wrong
    return {
        "cells": {f"{a}>{b}": float(cells[(a, b)]) for a in R.CLASSES for b in R.CLASSES},
        "song_wrong_id": float(wrong),
        "type1": nots / pred_song if pred_song else 0.0,
        "type2": (cells[("song", R.UNKNOWN)] + cells[("song", R.NOT_SINGING)]) / s_row if s_row else 0.0,
        "misid": wrong / s_row if s_row else 0.0,
    }


def _f(x):
    return None if x is None or (isinstance(x, float) and not np.isfinite(x)) else float(x)


def score_timelines(vods: list[dict], timelines: dict[str, dict], db_ids: set[str] | None,
                    min_state_s: float = MIN_STATE_S) -> dict:
    """Numbers of scripts/eval_live_sing_range.py (gt=confirmed times, same rules) as a dict."""
    tot_s, tot_r = R.empty_conf(0.0), R.empty_conf(0)
    errs_s, errs_e, pieces, flips, unmatched, nrng = [], [], [], [], 0, 0
    frac_bounds, lats, lat_missed, cpu, rss, cpu_per_h = [], [], 0, [], [], []
    have_live, scored, missing = 0, [], []
    for gt in vods:
        vid, dur = gt["video_id"], float(gt["duration_s"])
        tl = timelines.get(vid)
        if tl is None:
            missing.append(vid)
            continue
        g = R.fill_gaps(R.gt_ranges(gt, db_ids, ""), dur)
        pred = R.final_timeline(tl, dur, min_state_s)
        for q in R.merge_adjacent(pred):
            if R.label_class(q.label) != R.NOT_SINGING:
                frac_bounds += [abs(q.start - round(q.start)) > 1e-6, abs(q.end - round(q.end)) > 1e-6]
        tot_s = R.add_conf(tot_s, R.confusion(g, pred, dur))
        tot_r = R.add_conf(tot_r, R.confusion_ranges(g, pred))
        b = R.boundary_stats(R.merge_adjacent(g), pred)
        errs_s += b["start_err"]; errs_e += b["end_err"]; pieces += b["pieces"]; flips += b["flips"]
        unmatched += b["unmatched"]; nrng += b["n"]
        L = R.detection_latencies(g, tl.get("live"))
        if L is not None:
            have_live += 1
            lats += L["latency"]; lat_missed += L["missed"]
        c = tl.get("cost")
        if c:
            cpu.append(c["cpu_s"]); rss.append(c["peak_rss_mb"]); cpu_per_h.append(c["cpu_s"] / (c["audio_s"] / 3600))
        scored.append(vid)
    allerr = errs_s + errs_e
    ae = np.abs(np.array(allerr, dtype=float))
    out: dict = {
        "vods": scored, "missing": missing, "min_state_s": min_state_s,
        "drafts": sum(1 for g in vods if g.get("status") != "confirmed"),
        "trust_seconds": _conf_summary(tot_s), "trust_ranges": _conf_summary(tot_r),
        "boundary": {
            "true_singing_ranges": nrng, "unmatched": unmatched, "n": len(allerr),
            "median_s": _f(np.percentile(ae, 50)) if len(ae) else None,
            "p90_s": _f(np.percentile(ae, 90)) if len(ae) else None,
            "max_s": _f(ae.max()) if len(ae) else None,
            "share_lt_1s": R.subsecond_share(allerr), "share_lt_1s_start": R.subsecond_share(errs_s),
            "share_lt_1s_end": R.subsecond_share(errs_e),
            "signed_median_start_s": _f(np.median(errs_s)) if errs_s else None,
            "signed_median_end_s": _f(np.median(errs_e)) if errs_e else None,
            "off_grid_share": _f(np.mean(frac_bounds)) if frac_bounds else None,
        },
    }
    if pieces:
        pc = np.array(pieces)
        out["fragmentation"] = {"pieces_mean": float(pc.mean()), "share_one": float(np.mean(pc == 1)),
                                "share_many": float(np.mean(pc > 1)), "max": int(pc.max()),
                                "flips_mean": float(np.mean(flips)), "share_any_flip": float(np.mean(np.array(flips) > 0))}
    if cpu:
        out["cost"] = {"cpu_s_mean": float(np.mean(cpu)), "cpu_s_median": float(np.median(cpu)),
                       "cpu_s_per_h_mean": float(np.mean(cpu_per_h)), "cpu_s_per_h_median": float(np.median(cpu_per_h)),
                       "rss_mb_mean": float(np.mean(rss)), "rss_mb_median": float(np.median(rss)),
                       "note": "carried from the production run the cache was built from"}
    if have_live:
        l = np.array(lats, dtype=float)
        tot = len(lats) + lat_missed
        out["latency"] = {"vods": have_live, "detected": len(lats), "total": tot,
                          "detect_rate": len(lats) / tot if tot else None,
                          "median_s": _f(np.median(l)) if len(l) else None, "mean_s": _f(l.mean()) if len(l) else None,
                          "p90_s": _f(np.percentile(l, 90)) if len(l) else None,
                          "share_le_5s": _f(np.mean(l <= 5)) if len(l) else None}
    out["headline"] = headline(out)
    return out


def headline(s: dict) -> dict:
    lat, b, fr = s.get("latency", {}), s.get("boundary", {}), s.get("fragmentation", {})
    return {
        "type1_s": s["trust_seconds"]["type1"], "type2_s": s["trust_seconds"]["type2"],
        "misid_s": s["trust_seconds"]["misid"],
        "boundary_median_s": b.get("median_s"), "boundary_share_lt_1s": b.get("share_lt_1s"),
        "pieces_mean": fr.get("pieces_mean"), "detect_rate": lat.get("detect_rate"),
        "latency_median_s": lat.get("median_s"), "latency_share_le_5s": lat.get("share_le_5s"),
    }


# --------------------------------------------------------------------------- runs


def _now() -> str:
    return _dt.datetime.now().astimezone().isoformat(timespec="seconds")


def _write_json(p: Path, obj) -> None:
    tmp = p.with_name(p.name + ".tmp")
    tmp.write_text(json.dumps(obj, ensure_ascii=False, indent=1), encoding="utf-8")
    os.replace(tmp, p)


def _run_dir(run_id: str) -> Path:
    if not _RUN_ID.match(run_id or ""):
        raise ValueError(f"bad run id {run_id!r}")
    d = RUNS_DIR / run_id
    if not d.is_dir():
        raise KeyError(run_id)
    return d


def _read_status(d: Path) -> dict:
    try:
        st = json.loads((d / "status").read_text(encoding="utf-8"))
    except (OSError, ValueError):
        return {"status": "failed", "error": "status file missing or unreadable"}
    if st.get("status") == "running" and st.get("pid"):
        try:
            os.kill(int(st["pid"]), 0)
        except ProcessLookupError:
            st = dict(st, status="failed", error=st.get("error") or "run process exited without finishing")
        except PermissionError:
            pass
    return st


def start_run(params: dict, split: str = "dev") -> str:
    """Validate params, write the run dir and start the replay in a background process; returns the run id."""
    cfg, diff = make_config(params)
    dev_gt(split)  # rejects anything but dev
    RUNS_DIR.mkdir(parents=True, exist_ok=True)
    run_id = _dt.datetime.now().strftime("%Y%m%d-%H%M%S") + "-" + secrets.token_hex(3)
    d = RUNS_DIR / run_id
    d.mkdir()
    _write_json(d / "params.json", {"split": split, "params": dataclasses.asdict(cfg), "diff": diff,
                                    "created": _now()})
    env = dict(os.environ)
    env["PYTHONPATH"] = str(ROOT / "src") + (os.pathsep + env["PYTHONPATH"] if env.get("PYTHONPATH") else "")
    with open(d / "log", "ab") as log:
        proc = subprocess.Popen([sys.executable, "-m", "live_caught.admin.tuning", "_run", str(d)], cwd=ROOT, env=env,
                                stdout=log, stderr=subprocess.STDOUT, stdin=subprocess.DEVNULL, start_new_session=True)
    _write_json(d / "status", {"status": "running", "pid": proc.pid, "started": _now()})
    return run_id


def list_runs() -> list[dict]:
    out = []
    if not RUNS_DIR.is_dir():
        return out
    for d in sorted(RUNS_DIR.iterdir(), reverse=True):
        if not _RUN_ID.match(d.name) or not (d / "params.json").exists():
            continue
        p = json.loads((d / "params.json").read_text(encoding="utf-8"))
        st = _read_status(d)
        hl = None
        if (d / "scores.json").exists():
            hl = json.loads((d / "scores.json").read_text(encoding="utf-8")).get("headline")
        out.append({"id": d.name, "created": p.get("created"), "status": st.get("status"), "split": p.get("split"),
                    "params_diff": p.get("diff", {}), "headline": hl, "wall_s": st.get("wall_s")})
    return out


def get_run(run_id: str) -> dict:
    d = _run_dir(run_id)
    p = json.loads((d / "params.json").read_text(encoding="utf-8"))
    st = _read_status(d)
    scores = json.loads((d / "scores.json").read_text(encoding="utf-8")) if (d / "scores.json").exists() else None
    tls = {}
    td = d / "timelines"
    if td.is_dir():
        for f in sorted(td.glob("*.json")):
            tl = json.loads(f.read_text(encoding="utf-8"))
            tls[f.stem] = {"duration_s": tl.get("duration_s"), "segments": tl["segments"]}
    log_tail = (d / "log").read_text(encoding="utf-8", errors="replace").splitlines()[-20:] if (d / "log").exists() else []
    return {"id": run_id, "created": p.get("created"), "split": p.get("split"), "params": p["params"],
            "params_diff": p.get("diff", {}), "status": st.get("status"), "error": st.get("error"),
            "wall_s": st.get("wall_s"), "vod_stats": st.get("vods"), "scores": scores, "timelines": tls,
            "log_tail": log_tail}


def _replay_worker(args):
    vid, cache_dir, cfg_dict, out_path = args
    tl, stats = replay_vod(Path(cache_dir), StreamTrackerConfig(**cfg_dict))
    Path(out_path).write_text(json.dumps(tl, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    return vid, stats


def cached_vods(vods: list[dict]) -> tuple[list[str], list[str]]:
    have, missing = [], []
    for g in vods:
        (have if (CACHE_DIR / g["video_id"] / "meta.json").exists() else missing).append(g["video_id"])
    return have, missing


def execute_run(d: Path, workers: int | None = None) -> dict:
    """Body of a run (in the background process): replay every cached dev VOD, then score."""
    from concurrent.futures import ProcessPoolExecutor

    t0 = time.perf_counter()
    p = json.loads((d / "params.json").read_text(encoding="utf-8"))
    cfg = StreamTrackerConfig(**p["params"])
    vods = dev_gt(p["split"])
    have, missing = cached_vods(vods)
    print(f"[{_now()}] run {d.name}: {len(have)} cached dev VODs, missing cache: {missing}", flush=True)
    if not have:
        raise RuntimeError(f"no tuning cache under {CACHE_DIR}; build it with scripts/build_tuning_cache.py")
    (d / "timelines").mkdir(exist_ok=True)
    jobs = [(v, str(CACHE_DIR / v), dataclasses.asdict(cfg), str(d / "timelines" / f"{v}.json")) for v in have]
    workers = workers or max(1, min(len(jobs), (os.cpu_count() or 2) // 2))
    vstats = {}
    with ProcessPoolExecutor(max_workers=workers) as ex:
        for vid, stats in ex.map(_replay_worker, jobs):
            vstats[vid] = stats
            print(f"[{_now()}] {vid}: {stats}", flush=True)
    _, _, db_ids = _load_db()
    tls = {v: json.loads((d / "timelines" / f"{v}.json").read_text(encoding="utf-8")) for v in have}
    scores = score_timelines(vods, tls, db_ids)
    scores["missing_cache"] = missing
    _write_json(d / "scores.json", scores)
    wall = round(time.perf_counter() - t0, 1)
    print(f"[{_now()}] done in {wall}s: {scores['headline']}", flush=True)
    return {"wall_s": wall, "vods": vstats}


def _main_run(d: Path) -> int:
    st = json.loads((d / "status").read_text(encoding="utf-8")) if (d / "status").exists() else {}
    try:
        res = execute_run(d)
        _write_json(d / "status", st | {"status": "done", "finished": _now(), **res})
        return 0
    except Exception as e:  # noqa: BLE001 - recorded for the admin
        traceback.print_exc()
        _write_json(d / "status", st | {"status": "failed", "finished": _now(), "error": f"{type(e).__name__}: {e}"})
        return 1


def _main_score(timelines_dir: Path) -> int:
    _, _, db_ids = _load_db()
    vods = dev_gt("dev")
    tls = {g["video_id"]: json.loads((timelines_dir / f"{g['video_id']}.json").read_text(encoding="utf-8"))
           for g in vods if (timelines_dir / f"{g['video_id']}.json").exists()}
    print(json.dumps(score_timelines(vods, tls, db_ids), indent=1))
    return 0


if __name__ == "__main__":
    if len(sys.argv) == 3 and sys.argv[1] == "_run":
        sys.exit(_main_run(Path(sys.argv[2])))
    if len(sys.argv) == 3 and sys.argv[1] == "score":
        sys.exit(_main_score(Path(sys.argv[2])))
    raise SystemExit("usage: python -m live_caught.admin.tuning (_run <run_dir> | score <timelines_dir>)")
