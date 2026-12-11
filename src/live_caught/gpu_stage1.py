"""GPU-batched Stage-1 retrieval: per-shingle top-k cache + vectorised bucket voting.

Reproduces `retrieval.get_stage1_top_candidates` (RawCos + CSLS union, offset-bucket vote)
but the (shingle x DB) similarity / CSLS / top-k runs once for all shingles on CUDA, and the
vote for each sliding window is evaluated over the cached rows with numpy.
"""

from __future__ import annotations

import numpy as np
import torch

from .retrieval import ShingleIndex

VOTE_K = 15
HUB_K = 20


class Stage1Cache:
    def __init__(
        self,
        idx: ShingleIndex,
        ref_hub: np.ndarray,
        emb: np.ndarray,
        batch: int = 256,
        device: str = "cuda",
    ) -> None:
        self.idx = idx
        self.n_sh = len(emb)
        E = torch.from_numpy(np.ascontiguousarray(idx.embeddings)).to(device)
        hub = torch.from_numpy(np.asarray(ref_hub, dtype=np.float32)).to(device)
        k = min(VOTE_K, E.shape[0])
        raw_v, raw_i, cs_v, cs_i = [], [], [], []
        with torch.no_grad():
            for s in range(0, self.n_sh, batch):
                q = torch.from_numpy(np.ascontiguousarray(emb[s : s + batch], dtype=np.float32)).to(device)
                raw = q @ E.T
                q_hub = torch.topk(raw, HUB_K, dim=1).values.mean(dim=1, keepdim=True)
                csls = raw - 0.4 * (q_hub + hub[None, :])
                for mat, vs, is_ in ((raw, raw_v, raw_i), (csls, cs_v, cs_i)):
                    # deterministic tie-break: score desc, then DB row index asc
                    thr = torch.topk(mat, k, dim=1).values[:, -1:]
                    gt = mat > thr
                    eq = mat == thr
                    need = k - gt.sum(dim=1, keepdim=True)
                    keep = gt | (eq & (torch.cumsum(eq, dim=1, dtype=torch.int32) <= need))
                    del gt, eq
                    cols = keep.nonzero()[:, 1].view(mat.shape[0], k)  # ascending index per row
                    vals = torch.gather(mat, 1, cols)
                    srt = torch.sort(vals, dim=1, descending=True, stable=True)
                    vs.append(srt.values.cpu())
                    is_.append(torch.gather(cols, 1, srt.indices).cpu())
                    del keep, cols, vals
                del raw, csls
        del E
        torch.cuda.empty_cache()
        sid = np.asarray(idx.song_ids, dtype=np.int64)
        aid = np.asarray(idx.arrangement_ids, dtype=np.int64)
        off = np.asarray(idx.offsets_s, dtype=np.float64)
        self._rows = []
        for vs, is_ in ((raw_v, raw_i), (cs_v, cs_i)):
            v = torch.cat(vs).numpy().astype(np.float64)
            ii = torch.cat(is_).numpy()
            self._rows.append((v, sid[ii], aid[ii], off[ii]))

    @staticmethod
    def _vote(rows, i: int, M: int, offset_tol_s: float = 2.0, hop_s: float = 2.0):
        v, sid, aid, off = rows
        k = v.shape[1]
        sc = v[i : i + M]  # (M,k)
        s_ = sid[i : i + M]
        a_ = aid[i : i + M]
        qo = (np.arange(M, dtype=np.float64) * hop_s)[:, None]
        delta = off[i : i + M] - qo
        b = np.round(delta / offset_tol_s).astype(np.int64)
        m_idx = np.repeat(np.arange(M, dtype=np.int64), k)
        # expand the three neighbouring buckets
        sc3 = np.tile(sc.ravel(), 3)
        d3 = np.tile(delta.ravel(), 3)
        s3 = np.tile(s_.ravel(), 3)
        a3 = np.tile(a_.ravel(), 3)
        m3 = np.tile(m_idx, 3)
        nb3 = np.concatenate([b.ravel() - 1, b.ravel(), b.ravel() + 1])
        # max score per (sid, aid, nb, m): sort by key then score desc
        order = np.lexsort((-sc3, m3, nb3, a3, s3))
        s3, a3, nb3, m3, sc3, d3 = s3[order], a3[order], nb3[order], m3[order], sc3[order], d3[order]
        first = np.ones(len(s3), dtype=bool)
        first[1:] = (s3[1:] != s3[:-1]) | (a3[1:] != a3[:-1]) | (nb3[1:] != nb3[:-1]) | (m3[1:] != m3[:-1])
        s3, a3, nb3, m3, sc3, d3 = s3[first], a3[first], nb3[first], m3[first], sc3[first], d3[first]
        # group by bucket key
        kf = np.ones(len(s3), dtype=bool)
        kf[1:] = (s3[1:] != s3[:-1]) | (a3[1:] != a3[:-1]) | (nb3[1:] != nb3[:-1])
        gid = np.cumsum(kf) - 1
        G = int(gid[-1]) + 1
        cnt = np.bincount(gid, minlength=G)
        starts = np.concatenate([[0], np.cumsum(cnt)[:-1]])
        tot = np.bincount(gid, weights=sc3, minlength=G)
        # top3 mean: rank within group by score desc
        o2 = np.lexsort((-sc3, gid))
        g2, sc_s = gid[o2], sc3[o2]
        rank = np.arange(len(g2)) - starts[g2]
        t3 = np.bincount(g2[rank < 3], weights=sc_s[rank < 3], minlength=G)
        top3 = t3 / np.minimum(cnt, 3)
        score = 0.65 * top3 + 0.35 * (tot / cnt * cnt / float(M))
        # median of deltas per group
        o3 = np.lexsort((d3, gid))
        d_s = d3[o3]
        lo_i = starts + (cnt - 1) // 2
        hi_i = starts + cnt // 2
        med = 0.5 * (d_s[lo_i] + d_s[hi_i])
        g_sid = s3[starts]
        g_aid = a3[starts]
        # best bucket per sid (highest score; first bucket in key order on ties)
        o4 = np.lexsort((-score, g_sid))
        sid_o = g_sid[o4]
        keep = np.ones(len(o4), dtype=bool)
        keep[1:] = sid_o[1:] != sid_o[:-1]
        sel = o4[keep]
        res = [(int(g_sid[g]), (float(score[g]), int(g_aid[g]), float(med[g]))) for g in sel]
        res.sort(key=lambda kv: kv[1][0], reverse=True)
        return res

    def candidates(self, i: int, M: int, top_k: int = 6):
        j = min(self.n_sh, i + M)
        M = j - i
        r_raw = self._vote(self._rows[0], i, M)
        r_csls = self._vote(self._rows[1], i, M)
        raw_map = {sid: v for sid, v in r_raw}
        seen: set[int] = set()
        out: list[tuple[str, int, float, float]] = []
        for lst in (r_raw[:top_k], r_csls[:top_k]):
            for sid, (sc, aid, off) in lst:
                if sid in seen:
                    continue
                seen.add(sid)
                u = self.idx.idx_to_canonical_id[sid]
                r_sc = raw_map[sid][0] if sid in raw_map else sc
                out.append((u, aid, off, r_sc))
                if len(out) >= top_k:
                    break
            if len(out) >= top_k:
                break
        return out
