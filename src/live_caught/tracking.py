"""Stage-3 Bidirectional Slope-1 Stream Tracker & Boundary Timing Evaluation Metrics.

Combines:
  1. Online Forward Stage-3 Tracking (`Stage3StreamTracker`):
     - Requires either an unmistakable lock (`peak_z >= 3.4 & score >= 1.15`) or
       2 consecutive matching windows (`peak_z >= 2.85 & score >= 1.05`) to prevent
       single-window false locks during MC talk breaks.
     - Once locked, continuously verifies the active song strictly along its
       slope-1 diagonal (`offset_s + dt`, `±8s`) even if Stage-1 misses Top-K,
       bridging up to 16s of quiet verse/interlude without emitting trailing misses.
  2. Offline/End-of-Song Backward Slope-1 Intro Tracking + `t_zero` Snapping
     (`finalize_stream_segments`):
     - Anchors on the strongest `peak_z` window in each locked span so every
       arrangement (Original + Karaoke MR) gets its exact offset initialized.
     - Walks backward along `offset_s - dt` using Global-Argmax Slope-1 Geometric
       Lock (`|best_offset - pred_off| <= 2.5s & key == locked_key & peak_z >= 1.25`)
       to recover quiet acoustic/piano intros.
     - Computes `t_zero = median(start_s - offset_s)` from high-confidence interior
       windows to eliminate the 4–12s early-start bias of 16s sliding windows.
  3. Boundary Timing Evaluation (`evaluate_boundary_timing`):
     - First-class metrics for streaming song detection: Song Recall, Precision,
       Split Count, FP/hour, Start MAE, Start Median AE, Signed Bias, Within ±3/5/10s,
       and optional End MAE / Segment IoU.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Callable

import numpy as np

from .catalog import SongCatalog
from .signals import MultiSignalTrack, align_multisignal_fft, extract_multisignal
from .vectordb import ExternalVectorDB


@dataclass(frozen=True)
class StreamTrackerConfig:
    """Hyperparameters for Stage-3 bidirectional slope-1 tracking & segmentation."""

    # Forward lock thresholds
    strong_lock_peak_z: float = 3.4
    strong_lock_score: float = 1.15
    confirm_lock_peak_z: float = 2.85
    confirm_lock_score: float = 1.05
    # Forward stay-locked thresholds
    stay_peak_z: float = 2.25
    # A window continues the lock only if its offset advanced at playback speed (within this tolerance) in the
    # locked key.  Without it the +-slope1_search_radius_s search re-finds one hub passage forever.
    stay_offset_tol_s: float = 1.5
    override_peak_z: float = 3.3
    override_score: float = 1.25
    max_miss_streak: int = 4  # 4 x 4s = 16s bridge
    # Stage-2 alignment radii
    stage2_search_radius_s: float = 10.0
    slope1_search_radius_s: float = 8.0
    # Backward geometric lock thresholds
    geo_offset_tol_s: float = 2.5
    geo_min_peak_z: float = 1.25
    anchor_arr_min_peak_z: float = 1.35
    # Segmentation & Hold hysteresis
    min_locked_hits: int = 3
    hold_peak_z: float = 2.10
    hold_score: float = 0.95
    # Interior t_zero boundary snapping
    interior_min_offset_s: float = 8.0
    interior_min_peak_z: float = 2.2


@dataclass
class WindowObservation:
    """Per-window detection record produced by `Stage3StreamTracker.step()`."""

    t: float
    start_s: float
    end_s: float
    song_id: str
    aid: int
    title: str
    artist: str | None
    score: float
    peak_z: float
    s1: float
    offset_s: float
    semitone: int
    tracked: bool
    detected: bool = False
    detected_sid: str | None = None


@dataclass(frozen=True)
class SongSegment:
    """Final segmented song interval with snapped start/end boundaries and take count."""

    song_id: str
    title: str
    artist: str | None
    start_s: float
    end_s: float
    duration_s: float
    peak_z_max: float
    score_mean: float
    semitone: int
    hits: int
    take: int = 1


@dataclass(frozen=True)
class GroundTruthSegment:
    """Human-labeled song boundary for streaming timing evaluation."""

    start_s: float
    title: str
    song_id: str | None = None
    end_s: float | None = None


@dataclass(frozen=True)
class BoundaryTimingMetrics:
    """End-to-end streaming detection & boundary timing accuracy metrics."""

    gt_count: int
    pred_count: int
    matched_count: int
    split_count: int
    fp_count: int
    fp_per_hour: float
    song_recall: float
    song_precision: float
    start_mae_s: float
    start_median_ae_s: float
    start_bias_s: float
    within_3s_pct: float
    within_5s_pct: float
    within_10s_pct: float
    end_mae_s: float | None = None
    mean_iou: float | None = None
    per_song: tuple[dict, ...] = ()


class Stage3StreamTracker:
    """Stateful online Stage-2 + Stage-3 forward slope-1 tracker."""

    def __init__(
        self,
        db: ExternalVectorDB,
        uuid_to_aids: dict[str, list[int]],
        catalog: SongCatalog,
        config: StreamTrackerConfig | None = None,
    ) -> None:
        self.db = db
        self.uuid_to_aids = uuid_to_aids
        self.catalog = catalog
        self.cfg = config or StreamTrackerConfig()
        self.active_song: dict | None = None
        self.pending_lock: tuple[str, int, float, float] | None = None

    def reset(self) -> None:
        self.active_song = None
        self.pending_lock = None

    def step(
        self,
        t_start: float,
        end_s: float,
        q_sig: MultiSignalTrack,
        stage1_cands: list[tuple[str, int, float, float]],
    ) -> WindowObservation:
        """Process one sliding window `(t_start, end_s)` and update locked-song state."""
        cfg = self.cfg
        cands = list(stage1_cands)

        # Always verify the currently locked song strictly around its slope-1 predicted offset
        active_pred_off: float | None = None
        if self.active_song is not None:
            active_pred_off = self.active_song["offset_s"] + (t_start - self.active_song["last_t"])
            r_active = self.db.get_stage2_track(self.active_song["aid"])
            if r_active is None or active_pred_off > (r_active.bass_chroma.shape[0] / r_active.fps) + 4.0:
                self.active_song = None
                active_pred_off = None
            elif self.active_song["song_id"] not in {c[0] for c in cands}:
                cands.append((self.active_song["song_id"], self.active_song["aid"], active_pred_off, 0.55))

        scored = []
        active_al = None
        for u, aid, coarse_off, c_s1 in cands:
            best_al = None
            best_aid = aid
            if self.active_song is not None and u == self.active_song["song_id"] and active_pred_off is not None:
                r_sig = self.db.get_stage2_track(self.active_song["aid"])
                if r_sig is not None:
                    best_al = align_multisignal_fft(
                        q_sig, r_sig, coarse_offset_s=active_pred_off, search_radius_s=cfg.slope1_search_radius_s
                    )
                    best_aid = self.active_song["aid"]
            else:
                for a_i in self.uuid_to_aids.get(u, [aid]):
                    r_sig = self.db.get_stage2_track(a_i)
                    if r_sig is None:
                        continue
                    use_off = coarse_off if a_i == aid else None
                    al = align_multisignal_fft(
                        q_sig, r_sig, coarse_offset_s=use_off, search_radius_s=cfg.stage2_search_radius_s
                    )
                    if best_al is None or al.peak_zscore > best_al.peak_zscore:
                        best_al = al
                        best_aid = a_i
            if best_al is not None:
                comb = 0.45 * c_s1 + 0.45 * best_al.combined_score + 0.12 * best_al.peak_zscore
                item = (u, comb, best_al.peak_zscore, best_al.best_offset_s, best_al.best_semitone, c_s1, best_aid)
                scored.append(item)
                if self.active_song is not None and u == self.active_song["song_id"]:
                    active_al = item

        scored.sort(key=lambda x: x[1], reverse=True)
        bu, bsc, pz, boff, bkey, bs1, baid = scored[0]
        ssc = scored[1][1] if len(scored) > 1 else bsc - 0.5
        final_sc = bsc + 0.8 * (bsc - ssc)

        # Update Stage-3 locked-song state (never emit trailing miss-streak windows as tracked)
        tracked_sid: str | None = None
        if self.active_song is not None:
            other_strong = (bu != self.active_song["song_id"]) and (
                pz >= cfg.override_peak_z and final_sc >= cfg.override_score
            )
            on_slope = (
                active_al is not None
                and active_al[4] == self.active_song["semitone"]
                and abs(active_al[3] - active_pred_off) <= cfg.stay_offset_tol_s
            )
            if not other_strong and on_slope and active_al[2] >= cfg.stay_peak_z:
                self.active_song["offset_s"] = active_al[3]
                self.active_song["last_t"] = t_start
                self.active_song["aid"] = active_al[6]
                self.active_song["miss_streak"] = 0
                bu, bsc, pz, boff, bkey, bs1, baid = active_al
                final_sc = max(final_sc, bsc + 0.15)
                tracked_sid = bu
            elif not other_strong and self.active_song["miss_streak"] < cfg.max_miss_streak:
                self.active_song["miss_streak"] += 1
            else:
                self.active_song = None

        if self.active_song is None:
            if pz >= cfg.strong_lock_peak_z and final_sc >= cfg.strong_lock_score:
                self.active_song = {
                    "song_id": bu,
                    "aid": baid,
                    "offset_s": boff,
                    "semitone": bkey,
                    "last_t": t_start,
                    "miss_streak": 0,
                }
                tracked_sid = bu
                self.pending_lock = None
            elif pz >= cfg.confirm_lock_peak_z and final_sc >= cfg.confirm_lock_score:
                if self.pending_lock is not None and self.pending_lock[0] == bu:
                    self.active_song = {
                        "song_id": bu,
                        "aid": baid,
                        "offset_s": boff,
                        "semitone": bkey,
                        "last_t": t_start,
                        "miss_streak": 0,
                    }
                    tracked_sid = bu
                    self.pending_lock = None
                else:
                    self.pending_lock = (bu, baid, boff, t_start)
            else:
                self.pending_lock = None
        else:
            self.pending_lock = None

        sid_out = tracked_sid or bu
        work = self.catalog.get(sid_out)
        return WindowObservation(
            t=round(0.5 * (t_start + end_s), 1),
            start_s=round(t_start, 1),
            end_s=round(end_s, 1),
            song_id=sid_out,
            aid=int(baid),
            title=self.catalog.title_of(sid_out),
            artist=self.catalog.artist_of(sid_out),
            score=round(float(final_sc), 3),
            peak_z=round(float(pz), 2),
            s1=round(float(bs1), 3),
            offset_s=round(float(boff), 1),
            semitone=int(bkey),
            tracked=tracked_sid is not None,
        )


def finalize_stream_segments(
    observations: list[WindowObservation],
    db: ExternalVectorDB,
    uuid_to_aids: dict[str, list[int]],
    catalog: SongCatalog,
    get_window_signal: Callable[[float], MultiSignalTrack] | None = None,
    full_cqt: np.ndarray | None = None,
    fps: float = 25.0,
    ctx_s: float = 16.0,
    config: StreamTrackerConfig | None = None,
) -> list[SongSegment]:
    """Merge locked windows, run Peak-Anchored Backward Slope-1 Intro Tracking,
    apply Hold hysteresis, snap `start_s`/`end_s` via interior `t_zero`, and number takes.
    """
    cfg = config or StreamTrackerConfig()
    ctx_f = int(round(ctx_s * fps))

    if get_window_signal is None and full_cqt is not None:

        def _from_cqt(t_s: float) -> MultiSignalTrack:
            sf = int(round(t_s * fps))
            return extract_multisignal(full_cqt[:, sf : sf + ctx_f])

        get_window_signal = _from_cqt

    raw_hits: list[str | None] = []
    for obs in observations:
        is_hit = obs.tracked or (obs.peak_z >= cfg.confirm_lock_peak_z and obs.score >= cfg.confirm_lock_score)
        obs.detected = is_hit
        raw_hits.append(obs.song_id if is_hit else None)

    def _can_hold(obs: WindowObservation, sid: str) -> bool:
        return obs.song_id == sid and (obs.peak_z >= cfg.hold_peak_z or obs.score >= cfg.hold_score)

    # 1. Merge contiguous locked windows of the same song (bridging brief gaps)
    locked_spans: list[tuple[str, int, int]] = []
    i = 0
    while i < len(observations):
        sid = raw_hits[i]
        if sid is None:
            i += 1
            continue
        j = i
        hit_count = 1
        gap = 0
        while j + 1 < len(observations):
            nxt = raw_hits[j + 1]
            if nxt == sid:
                j += 1
                hit_count += 1
                gap = 0
            elif nxt is None and (_can_hold(observations[j + 1], sid) or gap < cfg.max_miss_streak):
                j += 1
                if not _can_hold(observations[j], sid):
                    gap += 1
                else:
                    gap = 0
            else:
                break
        while j > i and raw_hits[j] != sid:
            j -= 1
        if hit_count >= cfg.min_locked_hits:
            locked_spans.append((sid, i, j))
        i = j + 1

    # 2. Peak-Anchored Backward Slope-1 Intro Tracking + Hold + Interior t_zero Snapping
    segments: list[SongSegment] = []
    take_counts: dict[str, int] = {}

    for idx_s, (sid, lo, hi) in enumerate(locked_spans):
        prev_end = locked_spans[idx_s - 1][2] + 1 if idx_s > 0 else 0
        next_start = locked_spans[idx_s + 1][1] - 1 if idx_s + 1 < len(locked_spans) else len(observations) - 1

        if get_window_signal is not None:
            peak_pt = max(
                (p for p in observations[lo : hi + 1] if p.song_id == sid),
                key=lambda p: p.peak_z,
                default=observations[lo],
            )
            locked_key = int(
                round(float(np.median([p.semitone for p in observations[lo : hi + 1] if p.song_id == sid])))
            )
            q_anchor = get_window_signal(peak_pt.start_s)
            arr_state: dict[int, tuple[float, float]] = {}
            for a_i in uuid_to_aids.get(sid, [peak_pt.aid]):
                r_i = db.get_stage2_track(a_i)
                if r_i is None:
                    continue
                al_a = align_multisignal_fft(q_anchor, r_i)
                if al_a.best_semitone == locked_key and (
                    a_i == peak_pt.aid or al_a.peak_zscore >= cfg.anchor_arr_min_peak_z
                ):
                    arr_state[a_i] = (float(al_a.best_offset_s), float(peak_pt.start_s))
            if not arr_state and db.get_stage2_track(peak_pt.aid) is not None:
                arr_state[peak_pt.aid] = (float(peak_pt.offset_s), float(peak_pt.start_s))

            if arr_state:
                best_lo = lo
                miss_streak = 0
                k = lo - 1
                while k >= prev_end:
                    t_k = float(observations[k].start_s)
                    if all(co - (ct - t_k) < -6.0 for co, ct in arr_state.values()):
                        break
                    q_sig_k = get_window_signal(t_k)
                    best_hit = None
                    for a_i, (cur_off, cur_t) in list(arr_state.items()):
                        pred_off = cur_off - (cur_t - t_k)
                        if pred_off < -6.0:
                            continue
                        r_i = db.get_stage2_track(a_i)
                        if r_i is None:
                            continue
                        al_g = align_multisignal_fft(q_sig_k, r_i)
                        geo_hit = (
                            abs(al_g.best_offset_s - pred_off) <= cfg.geo_offset_tol_s
                            and al_g.best_semitone == locked_key
                            and al_g.peak_zscore >= cfg.geo_min_peak_z
                        )
                        al_use = al_g
                        if not geo_hit:
                            al_loc = align_multisignal_fft(
                                q_sig_k,
                                r_i,
                                coarse_offset_s=max(0.0, pred_off),
                                search_radius_s=cfg.slope1_search_radius_s,
                            )
                            if (
                                al_loc.peak_zscore >= cfg.stay_peak_z
                                and al_loc.best_semitone == locked_key
                                and abs(al_loc.best_offset_s - pred_off) <= cfg.geo_offset_tol_s
                            ):
                                geo_hit = True
                                al_use = al_loc
                        if geo_hit:
                            arr_state[a_i] = (float(al_use.best_offset_s), t_k)
                            if best_hit is None or al_use.peak_zscore > best_hit.peak_zscore:
                                best_hit = al_use

                    if best_hit is not None:
                        best_lo = k
                        miss_streak = 0
                        w_k = catalog.get(sid)
                        pt_k = observations[k]
                        pt_k.song_id = sid
                        pt_k.title = catalog.title_of(sid)
                        pt_k.artist = catalog.artist_of(sid)
                        pt_k.peak_z = round(float(best_hit.peak_zscore), 2)
                        pt_k.offset_s = round(float(best_hit.best_offset_s), 1)
                        pt_k.semitone = int(best_hit.best_semitone)
                        pt_k.tracked = True
                    elif miss_streak < cfg.max_miss_streak:
                        miss_streak += 1
                    else:
                        break
                    k -= 1
                lo = best_lo

        # Bidirectional Hold expansion
        while lo > prev_end and _can_hold(observations[lo - 1], sid):
            lo -= 1
        while hi < next_start:
            if _can_hold(observations[hi + 1], sid):
                hi += 1
            elif hi + 2 <= next_start and _can_hold(observations[hi + 2], sid):
                hi += 2
            else:
                break

        pts = observations[lo : hi + 1]
        w = catalog.get(sid)
        for p in pts:
            p.detected = True
            p.detected_sid = sid
            p.song_id = sid
            p.title = catalog.title_of(sid)
            p.artist = catalog.artist_of(sid)

        med_key = int(round(float(np.median([p.semitone for p in pts if p.song_id == sid]))))
        prev_seg_end = segments[-1].end_s if segments else 0.0

        # Interior slope-1 t_zero snapping
        aid_counts: dict[int, int] = {}
        for p in pts:
            if p.offset_s >= cfg.interior_min_offset_s and p.peak_z >= cfg.interior_min_peak_z:
                aid_counts[p.aid] = aid_counts.get(p.aid, 0) + 1
        main_aid = max(aid_counts, key=aid_counts.get) if aid_counts else observations[lo].aid
        interior_t0 = [
            float(p.start_s) - float(p.offset_s)
            for p in pts
            if p.aid == main_aid and p.offset_s >= cfg.interior_min_offset_s and p.peak_z >= cfg.interior_min_peak_z
        ]
        t_zero = float(np.median(interior_t0)) if interior_t0 else None

        lo_start = float(observations[lo].start_s)
        hi_start = float(observations[hi].start_s)
        hi_end = float(observations[hi].end_s)

        if t_zero is not None and (lo_start - 10.0) <= t_zero <= (lo_start + 14.0):
            seg_start = max(prev_seg_end, t_zero)
        else:
            seg_start = max(prev_seg_end, lo_start + 4.0)

        r_main = db.get_stage2_track(main_aid)
        seg_end = hi_end
        if t_zero is not None and r_main is not None:
            ref_end = t_zero + (r_main.bass_chroma.shape[0] / r_main.fps)
            if hi_start <= ref_end <= hi_end:
                seg_end = ref_end
        seg_end = max(seg_start + 4.0, seg_end)

        take_counts[sid] = take_counts.get(sid, 0) + 1
        segments.append(
            SongSegment(
                song_id=sid,
                title=catalog.title_of(sid),
                artist=catalog.artist_of(sid),
                start_s=round(seg_start, 1),
                end_s=round(seg_end, 1),
                duration_s=round(seg_end - seg_start, 1),
                peak_z_max=round(max(p.peak_z for p in pts), 2),
                score_mean=round(float(np.mean([p.score for p in pts])), 3),
                semitone=med_key,
                hits=len(pts),
                take=take_counts[sid],
            )
        )

    return segments


def _norm_title(s: str) -> str:
    return "".join(ch.lower() for ch in s if ch.isalnum())


def evaluate_boundary_timing(
    gt_segments: list[GroundTruthSegment],
    pred_segments: list[SongSegment],
    stream_duration_s: float,
    match_window_s: float = 45.0,
) -> BoundaryTimingMetrics:
    """Evaluate streaming detection accuracy and boundary timing precision.

    Matches each ground-truth song to predicted segments whose start falls within
    `match_window_s` (or overlaps the GT interval) and matches `song_id` (if given)
    or normalized title. Additional same-song segments covering the same GT song
    are counted as `split_count`; unmatched predicted segments are counted as `fp_count`.
    """
    gt_sorted = sorted(gt_segments, key=lambda g: g.start_s)
    pred_sorted = sorted(pred_segments, key=lambda p: p.start_s)

    used_pred: set[int] = set()
    start_errs: list[float] = []
    end_errs: list[float] = []
    ious: list[float] = []
    split_count = 0
    matched_count = 0
    per_song: list[dict] = []

    for gi, gt in enumerate(gt_sorted):
        next_gt_start = gt_sorted[gi + 1].start_s if gi + 1 < len(gt_sorted) else stream_duration_s
        gt_end = gt.end_s if gt.end_s is not None else min(next_gt_start, gt.start_s + 300.0)
        gt_norm = _norm_title(gt.title)

        # Find all predicted segments matching this GT song within its time window
        candidates: list[int] = []
        for pi, p in enumerate(pred_sorted):
            if pi in used_pred:
                continue
            id_match = (gt.song_id is not None and p.song_id == gt.song_id) or (
                gt_norm != "" and (gt_norm in _norm_title(p.title) or _norm_title(p.title) in gt_norm)
            )
            time_overlap = (abs(p.start_s - gt.start_s) <= match_window_s) or (
                p.start_s >= gt.start_s - 20.0 and p.start_s < gt_end - 10.0
            )
            if id_match and time_overlap:
                candidates.append(pi)

        if not candidates:
            per_song.append(
                {"gt_start_s": gt.start_s, "gt_title": gt.title, "matched": False, "pred_start_s": None, "err_s": None}
            )
            continue

        matched_count += 1
        # Primary match is the earliest segment covering this song; extra same-song pieces are splits
        primary_i = candidates[0]
        p0 = pred_sorted[primary_i]
        for ci in candidates:
            used_pred.add(ci)
        if len(candidates) > 1:
            split_count += len(candidates) - 1

        err = p0.start_s - gt.start_s
        start_errs.append(err)
        if gt.end_s is not None:
            p_end = pred_sorted[candidates[-1]].end_s
            end_errs.append(p_end - gt.end_s)
            inter = max(0.0, min(p_end, gt.end_s) - max(p0.start_s, gt.start_s))
            union = max(1e-6, max(p_end, gt.end_s) - min(p0.start_s, gt.start_s))
            ious.append(inter / union)

        per_song.append(
            {
                "gt_start_s": gt.start_s,
                "gt_title": gt.title,
                "matched": True,
                "pred_start_s": p0.start_s,
                "pred_end_s": pred_sorted[candidates[-1]].end_s,
                "pred_title": p0.title,
                "err_s": round(err, 2),
                "splits": len(candidates) - 1,
            }
        )

    fp_count = len(pred_sorted) - len(used_pred)
    hours = max(1e-6, stream_duration_s / 3600.0)
    ae = np.abs(start_errs) if start_errs else np.array([], dtype=np.float64)

    return BoundaryTimingMetrics(
        gt_count=len(gt_sorted),
        pred_count=len(pred_sorted),
        matched_count=matched_count,
        split_count=split_count,
        fp_count=fp_count,
        fp_per_hour=round(fp_count / hours, 2),
        song_recall=round(matched_count / max(1, len(gt_sorted)), 4),
        song_precision=round(matched_count / max(1, len(pred_sorted)), 4),
        start_mae_s=round(float(ae.mean()), 2) if len(ae) else float("nan"),
        start_median_ae_s=round(float(np.median(ae)), 2) if len(ae) else float("nan"),
        start_bias_s=round(float(np.mean(start_errs)), 2) if start_errs else float("nan"),
        within_3s_pct=round(float((ae <= 3.0).mean() * 100.0), 1) if len(ae) else 0.0,
        within_5s_pct=round(float((ae <= 5.0).mean() * 100.0), 1) if len(ae) else 0.0,
        within_10s_pct=round(float((ae <= 10.0).mean() * 100.0), 1) if len(ae) else 0.0,
        end_mae_s=round(float(np.abs(end_errs).mean()), 2) if end_errs else None,
        mean_iou=round(float(np.mean(ious)), 4) if ious else None,
        per_song=tuple(per_song),
    )
