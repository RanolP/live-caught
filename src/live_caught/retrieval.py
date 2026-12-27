"""Shingle retrieval, AS-Norm calibration, slope-1 diagonal voting, and open-set metrics."""

from __future__ import annotations

from dataclasses import dataclass
import numpy as np

from .catalog import SongCatalog, SongWork


@dataclass(frozen=True)
class MatchResult:
    song_id: int
    score: float
    margin: float
    offset_s: float
    diagonal_inliers: int


@dataclass(frozen=True)
class RealDetectionResult:
    """Public detector output (`RealEntry` when matched, or `None` when rejected)."""

    entry: SongWork
    score: float
    margin: float
    offset_s: float
    diagonal_inliers: int


class ShingleIndex:
    """In-memory L2-normalized shingle index with AS-Norm and diagonal offset voting."""

    def __init__(
        self,
        embeddings: np.ndarray,
        song_ids: np.ndarray,
        offsets_s: np.ndarray,
        cohort: np.ndarray | None = None,
        asnorm_top_k: int = 50,
        idx_to_canonical_id: dict[int, str] | None = None,
        catalog: SongCatalog | None = None,
        arrangement_ids: np.ndarray | None = None,
        s1_scale: float = 1.0,
        s1_offset: float = 0.0,
    ) -> None:
        self.s1_scale, self.s1_offset = s1_scale, s1_offset  # reported Stage-1 score = s1_scale * score + s1_offset
        self.embeddings = np.asarray(embeddings, dtype=np.float32)  # (N, D)
        self.song_ids = np.asarray(song_ids, dtype=np.int32)  # (N,)
        self.offsets_s = np.asarray(offsets_s, dtype=np.float32)  # (N,)
        self.arrangement_ids = (
            np.asarray(arrangement_ids, dtype=np.int32)
            if arrangement_ids is not None
            else np.zeros(len(self.song_ids), dtype=np.int32)
        )
        self.unique_songs = np.unique(self.song_ids)
        self.asnorm_top_k = asnorm_top_k
        self.idx_to_canonical_id = idx_to_canonical_id or {}
        self.catalog = catalog

        # Precompute reference cohort statistics for AS-Norm if cohort provided
        if cohort is not None and len(cohort) > 0:
            self.cohort = np.asarray(cohort, dtype=np.float32)
            k = min(asnorm_top_k, len(self.cohort))
            ref_coh = self.embeddings @ self.cohort.T  # (N, C)
            top_rc = np.partition(ref_coh, -k, axis=1)[:, -k:]
            self.ref_mean = top_rc.mean(axis=1).astype(np.float32)
            self.ref_std = (top_rc.std(axis=1) + 1e-4).astype(np.float32)
        else:
            self.cohort = None
            self.ref_mean = None
            self.ref_std = None

    def score_matrix(self, query_embs: np.ndarray, use_asnorm: bool = True) -> np.ndarray:
        """Compute (M, N) similarity matrix (raw cosine or AS-Norm)."""
        raw = query_embs @ self.embeddings.T  # (M, N)
        if not use_asnorm or self.cohort is None:
            return raw

        k = min(self.asnorm_top_k, len(self.cohort))
        q_coh = query_embs @ self.cohort.T  # (M, C)
        top_qc = np.partition(q_coh, -k, axis=1)[:, -k:]
        q_mean = top_qc.mean(axis=1, keepdims=True)
        q_std = top_qc.std(axis=1, keepdims=True) + 1e-4

        z_q = (raw - q_mean) / q_std
        z_r = (raw - self.ref_mean[None, :]) / self.ref_std[None, :]
        return 0.5 * (z_q + z_r)

    def match_sequence(
        self,
        query_embs: np.ndarray,
        query_offsets_s: np.ndarray,
        use_asnorm: bool = True,
        offset_tol_s: float = 1.25,
        top_shingles_per_hop: int = 5,
    ) -> MatchResult:
        """Match M consecutive query shingles via slope-1 diagonal offset voting.

        Returns the best candidate MatchResult; caller applies threshold on
        `score` (and optionally `margin` / `diagonal_inliers`) to accept or return null.
        """
        M = query_embs.shape[0]
        sim = self.score_matrix(query_embs, use_asnorm=use_asnorm)  # (M, N)

        if M == 1:
            idx = np.argsort(sim[0])[::-1]
            best_i = int(idx[0])
            best_song = int(self.song_ids[best_i])
            best_score = float(sim[0, best_i])
            # Best score from a different song for margin
            second_score = best_score
            for j in idx[1:]:
                if int(self.song_ids[j]) != best_song:
                    second_score = float(sim[0, j])
                    break
            return MatchResult(
                song_id=best_song,
                score=best_score,
                margin=best_score - second_score,
                offset_s=float(self.offsets_s[best_i]),
                diagonal_inliers=1,
            )

        # Multi-shingle slope-1 diagonal voting:
        # For each hop m, take top-K matching reference shingles and vote on
        # (song_id, delta_bin = round((ref_offset - query_offset) / offset_tol_s))
        k = min(top_shingles_per_hop, sim.shape[1])
        top_idx = np.argpartition(sim, -k, axis=1)[:, -k:]  # (M, k)

        # Collect candidate (song_id, arrangement_id, start_offset) hypotheses
        # Voting per (song_id, arrangement_id) keeps timestamps coherent across
        # multiple arrangements (original, MR, cover) stored under one UUIDv4!
        song_best: dict[int, tuple[float, float, int]] = {}
        buckets: dict[tuple[int, int, int], list[tuple[int, float, float]]] = {}
        for m in range(M):
            q_off = float(query_offsets_s[m])
            for idx in top_idx[m]:
                sid = int(self.song_ids[idx])
                aid = int(self.arrangement_ids[idx])
                r_off = float(self.offsets_s[idx])
                sc = float(sim[m, idx])
                delta = r_off - q_off
                b = int(round(delta / offset_tol_s))
                for nb in (b - 1, b, b + 1):
                    key = (sid, aid, nb)
                    buckets.setdefault(key, []).append((m, sc, delta))

        for (sid, _, _), votes in buckets.items():
            # Keep best score per hop m in this diagonal bucket
            per_hop: dict[int, tuple[float, float]] = {}
            for m, sc, delta in votes:
                if m not in per_hop or sc > per_hop[m][0]:
                    per_hop[m] = (sc, delta)
            inliers = len(per_hop)
            mean_sc = float(np.mean([v[0] for v in per_hop.values()]))
            # Reward consistent diagonal hits across hops (precision-oriented!)
            combined = mean_sc * (inliers / float(M))
            med_delta = float(np.median([v[1] for v in per_hop.values()]))
            prev = song_best.get(sid)
            if prev is None or combined > prev[0]:
                song_best[sid] = (combined, med_delta, inliers)

        if not song_best:
            return MatchResult(song_id=-1, score=-1e9, margin=0.0, offset_s=0.0, diagonal_inliers=0)

        ranked = sorted(song_best.items(), key=lambda kv: kv[1][0], reverse=True)
        best_sid, (best_sc, best_off, best_inliers) = ranked[0]
        second_sc = ranked[1][1][0] if len(ranked) > 1 else best_sc - 1.0
        return MatchResult(
            song_id=best_sid,
            score=best_sc,
            margin=best_sc - second_sc,
            offset_s=best_off,
            diagonal_inliers=best_inliers,
        )

    def detect(
        self,
        query_embs: np.ndarray,
        query_offsets_s: np.ndarray,
        threshold: float,
        min_margin: float = 0.0,
        use_asnorm: bool = True,
        offset_tol_s: float = 1.25,
    ) -> RealDetectionResult | None:
        """Open-set detection returning `None` (null) or `RealDetectionResult` with canonical `SongWork`."""
        res = self.match_sequence(
            query_embs,
            query_offsets_s,
            use_asnorm=use_asnorm,
            offset_tol_s=offset_tol_s,
        )
        if res.song_id < 0 or res.score < threshold or res.margin < min_margin:
            return None
        canonical_id = self.idx_to_canonical_id.get(res.song_id)
        if canonical_id is None or self.catalog is None:
            raise ValueError("ShingleIndex.detect() requires idx_to_canonical_id and catalog")
        entry = self.catalog.get(canonical_id)
        if entry is None:
            return None
        return RealDetectionResult(
            entry=entry,
            score=res.score,
            margin=res.margin,
            offset_s=res.offset_s,
            diagonal_inliers=res.diagonal_inliers,
        )

    def match_long_context(
        self,
        query_embs: np.ndarray,
        query_offsets_s: np.ndarray,
        offset_tol_s: float = 2.0,
        top_k_per_hop: int = 10,
        margin_alpha: float = 0.8,
    ) -> MatchResult:
        """Progressive long-context (8s -> 16s -> 24s) diagonal accumulation + margin calibration.

        Blends top-3 signature moments (e.g. guitar riff, chorus hook, top note) with
        sustained slope-1 diagonal coverage across hops, per (song_id, arrangement_id).
        """
        M = len(query_embs)
        sim = query_embs @ self.embeddings.T  # (M, N)

        if M == 1:
            order = np.argsort(sim[0])[::-1]
            best_i = int(order[0])
            best_sid = int(self.song_ids[best_i])
            best_sc = float(sim[0, best_i])
            second_sc = best_sc - 0.5
            for j in order[1:]:
                if int(self.song_ids[j]) != best_sid:
                    second_sc = float(sim[0, j])
                    break
            margin = best_sc - second_sc
            return MatchResult(
                song_id=best_sid,
                score=best_sc + margin_alpha * margin,
                margin=margin,
                offset_s=float(self.offsets_s[best_i]),
                diagonal_inliers=1,
            )

        k = min(top_k_per_hop, sim.shape[1])
        top_idx = np.argpartition(sim, -k, axis=1)[:, -k:]
        buckets: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
        for m in range(M):
            q_off = float(query_offsets_s[m])
            for i in top_idx[m]:
                sid = int(self.song_ids[i])
                aid = int(self.arrangement_ids[i])
                r_off = float(self.offsets_s[i])
                sc = float(sim[m, i])
                delta = r_off - q_off
                b = int(round(delta / offset_tol_s))
                for nb in (b - 1, b, b + 1):
                    d = buckets.setdefault((sid, aid, nb), {})
                    if m not in d or sc > d[m][0]:
                        d[m] = (sc, delta)

        song_best: dict[int, tuple[float, float, int]] = {}
        for (sid, _, _), per_hop in buckets.items():
            vals = sorted((v[0] for v in per_hop.values()), reverse=True)
            top3 = float(np.mean(vals[: min(3, len(vals))]))
            cov = len(vals) / float(M)
            score = 0.65 * top3 + 0.35 * (float(np.mean(vals)) * cov)
            med_delta = float(np.median([v[1] for v in per_hop.values()]))
            prev = song_best.get(sid)
            if prev is None or score > prev[0]:
                song_best[sid] = (score, med_delta, len(vals))

        ranked = sorted(song_best.items(), key=lambda kv: kv[1][0], reverse=True)
        best_sid, (best_sc, best_off, inliers) = ranked[0]
        second_sc = ranked[1][1][0] if len(ranked) > 1 else best_sc - 0.5
        margin = best_sc - second_sc
        return MatchResult(
            song_id=best_sid,
            score=best_sc + margin_alpha * margin,
            margin=margin,
            offset_s=best_off,
            diagonal_inliers=inliers,
        )


def compute_auroc(pos_scores: np.ndarray, neg_scores: np.ndarray) -> float:
    """Exact AUROC via rank sum."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan")
    scores = np.concatenate([pos_scores, neg_scores])
    labels = np.concatenate([np.ones(len(pos_scores)), np.zeros(len(neg_scores))])
    order = np.argsort(scores)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(scores) + 1)
    pos_rank_sum = ranks[labels == 1].sum()
    n_pos = float(len(pos_scores))
    n_neg = float(len(neg_scores))
    return float((pos_rank_sum - n_pos * (n_pos + 1.0) / 2.0) / (n_pos * n_neg))


def tpr_at_far(pos_scores: np.ndarray, neg_scores: np.ndarray, target_far: float) -> tuple[float, float]:
    """Return (TPR, threshold) at a given False Acceptance Rate (e.g. 0.01 or 0.001)."""
    if len(pos_scores) == 0 or len(neg_scores) == 0:
        return float("nan"), float("nan")
    thresh = float(np.quantile(neg_scores, 1.0 - target_far))
    tpr = float(np.mean(pos_scores > thresh))
    return tpr, thresh


def get_stage1_top_candidates(
    idx: ShingleIndex,
    ref_hub: np.ndarray,
    qe: np.ndarray,
    qo: np.ndarray,
    top_k: int = 8,
    offset_tol_s: float = 2.0,
) -> list[tuple[str, int, float, float]]:
    """Return Top-K unique song candidates: (song_uuid, arr_id, coarse_offset_s, stage1_score).

    Unions RawCos + CSLS candidates for high Stage-1 Top-K recall.
    """
    E = idx.embeddings
    M = len(qe)
    raw = qe @ E.T  # (M, N)
    q_hub = np.partition(raw, -20, axis=1)[:, -20:].mean(axis=1, keepdims=True)
    csls = raw - 0.4 * (q_hub + ref_hub[None, :])

    def _vote(sim_mat: np.ndarray):
        k = min(15, sim_mat.shape[1])
        top_idx = np.argpartition(sim_mat, -k, axis=1)[:, -k:]
        buckets: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
        for m in range(M):
            q_off = float(qo[m])
            for i in top_idx[m]:
                sid = int(idx.song_ids[i])
                aid = int(idx.arrangement_ids[i])
                r_off = float(idx.offsets_s[i])
                sc = float(sim_mat[m, i])
                delta = r_off - q_off
                b = int(round(delta / offset_tol_s))
                for nb in (b - 1, b, b + 1):
                    d = buckets.setdefault((sid, aid, nb), {})
                    if m not in d or sc > d[m][0]:
                        d[m] = (sc, delta)
        best: dict[int, tuple[float, int, float]] = {}
        for (sid, aid, _), per_hop in buckets.items():
            vals = sorted((v[0] for v in per_hop.values()), reverse=True)
            top3 = float(np.mean(vals[: min(3, len(vals))]))
            sc = 0.65 * top3 + 0.35 * (float(np.mean(vals)) * len(vals) / float(M))
            off = float(np.median([v[1] for v in per_hop.values()]))
            if sid not in best or sc > best[sid][0]:
                best[sid] = (sc, aid, off)
        return sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)

    r_raw = _vote(raw)
    r_csls = _vote(csls)
    raw_map = {sid: (sc, aid, off) for sid, (sc, aid, off) in r_raw}

    seen: set[int] = set()
    out: list[tuple[str, int, float, float]] = []
    for lst in (r_raw[:top_k], r_csls[:top_k]):
        for sid, (sc, aid, off) in lst:
            if sid in seen:
                continue
            seen.add(sid)
            u = idx.idx_to_canonical_id[sid]
            r_sc = raw_map[sid][0] if sid in raw_map else sc
            out.append((u, aid, off, idx.s1_scale * r_sc + idx.s1_offset))
            if len(out) >= top_k:
                break
        if len(out) >= top_k:
            break
    return out


def encode_cqt_shingles(
    model,
    fe,
    cqt: np.ndarray,
    window_s: float = 8.0,
    hop_s: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    """Slice a log-CQT into CMVN-normalized shingles and encode with `model`."""
    import torch

    shingles, offsets = fe.slice_shingles(cqt, window_s=window_s, hop_s=hop_s)
    m = shingles.mean(axis=(1, 2), keepdims=True)
    sd = shingles.std(axis=(1, 2), keepdims=True) + 1e-4
    shingles = ((shingles - m) / sd)[:, None, :, :]
    device = next(model.parameters()).device
    x = torch.from_numpy(shingles).to(device)
    use_amp = device.type == "cuda"
    with torch.no_grad(), torch.autocast(device_type=device.type, dtype=torch.bfloat16, enabled=use_amp):
        z = model(x)
    return z.float().cpu().numpy(), offsets
