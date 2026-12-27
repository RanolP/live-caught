"""The one Stage-1 / query-signal / Stage-2 pipeline of the stream timeline build (whole VODs, batched on the GPU).

Every quantity that does not depend on tracker state is computed for all steps of all VODs at once:

  log_cqt_gpu          log-CQT of a whole VOD                       = LogFreqFrontend.log_cqt(cmvn=False)
  encode_gpu           embeddings + P(singing) of every shingle     = encode_with_singing
  Stage1Index          top-k rows and voted candidates per window   = retrieval.get_stage1_top_candidates (RawCos + CSLS)
  query_signals        (n, T5, 28) bass|dlnco|onset per context     = extract_multisignal
  RefBank.align        many (query, ref, lo, hi) alignments         = align_multisignal_fft
  resolve_active       the windows that do depend on tracker state (the locked song around its slope-1 prediction)

The semantics are those of the functions on the right; only float rounding differs.  `prepare_vod` + `align_vods` +
`vod_tables` chain them; `live_caught.stream_replay.replay` then runs the real CPU Stage3StreamTracker on the tables
(scripts/build_demo_timelines_fast.py, scripts/build_tuning_cache.py).
"""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np
import torch

from . import signals as _sig

VOTE_K = 15  # Stage-1 DB rows per shingle
HUB_K = 20  # CSLS hubness neighbours
QFPS = 5.0
HOP5 = 10  # 2 s step in 5 fps frames
TOP_K = 6
_W = (0.45, 0.35, 0.20)


# --------------------------------------------------------------------------- front end and encoder


@torch.no_grad()
def log_cqt_gpu(fe, audio: torch.Tensor, chunk: int = 1 << 16) -> torch.Tensor:
    """(n_bins, T) log-CQT of 1-D float32 audio that is already on the GPU."""
    n_fft, hop = fe.cfg.n_fft, fe.cfg.hop_length
    if len(audio) < n_fft:
        audio = torch.nn.functional.pad(audio, (0, n_fft - len(audio)))
    win = torch.from_numpy(fe.window).to(audio.device)
    fb = torch.from_numpy(fe.filterbank).to(audio.device)
    fr = audio.unfold(0, n_fft, hop)
    out = torch.empty(fb.shape[0], fr.shape[0], device=audio.device)
    for s in range(0, fr.shape[0], chunk):
        sp = torch.fft.rfft(fr[s : s + chunk] * win, dim=1)
        pw = sp.real.square() + sp.imag.square()
        out[:, s : s + chunk] = torch.log1p((pw @ fb.T) * 100.0).T
    return out


@torch.no_grad()
def encode_gpu(model, head_net, cqt: torch.Tensor, hop_f: int = 50, win_f: int = 200, batch: int = 256):
    """(n,128) embeddings and (n,) singing probability (None without `head_net`), both on the GPU; per-shingle CMVN.

    The CMVN runs where `cqt` lives.  The network runs in bf16, so a last-bit change of its input moves the embedding
    by up to ~2.5e-3; only a CPU `cqt` from LogFreqFrontend reproduces encode_with_singing bit for bit."""
    dev = next(model.parameters()).device
    w = cqt.unfold(1, win_f, hop_f).permute(1, 0, 2)  # (n, F, win)
    embs, ps = [], []
    cap: list[torch.Tensor] = []
    hk = model.head.register_forward_pre_hook(lambda _m, inp: cap.append(inp[0]))
    cl = next(model.parameters()).dim() == 4 and next(model.parameters()).is_contiguous(memory_format=torch.channels_last)
    try:
        for s in range(0, len(w), batch):
            x = w[s : s + batch].contiguous()
            x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True, unbiased=False) + 1e-4)
            x = x.to(dev).unsqueeze(1).contiguous(memory_format=torch.channels_last if cl else torch.contiguous_format)
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(x)
            embs.append(z.float())
            h = cap.pop()
            if head_net is not None:
                ps.append(torch.sigmoid(head_net(h.float())).squeeze(-1))
    finally:
        hk.remove()
    return torch.cat(embs), (torch.cat(ps) if ps else None)


# --------------------------------------------------------------------------- Stage-1


def _topk_stable(mat: torch.Tensor, k: int, pad: int = 17):
    """Top-k per row, score descending and then column ascending (ties at the k-th place included)."""
    kk = min(k + pad, mat.shape[1])
    v, i = torch.topk(mat, kk, dim=1)
    tied = torch.nonzero(v[:, -1] == v[:, k - 1])[:, 0] if kk < mat.shape[1] else []
    i, o = torch.sort(i, dim=1)
    v = torch.gather(v, 1, o)
    v, o = torch.sort(v, dim=1, descending=True, stable=True)
    v, i = v[:, :k].contiguous(), torch.gather(i, 1, o)[:, :k]
    for r in tied.split(16) if len(tied) else ():  # more ties at the cut than the padding holds (silent windows)
        a, b = torch.sort(mat[r], dim=1, descending=True, stable=True)
        v[r], i[r] = a[:, :k], b[:, :k]
    return v, i


def _starts(key: torch.Tensor) -> torch.Tensor:
    f = torch.ones(len(key), dtype=torch.bool, device=key.device)
    f[1:] = key[1:] != key[:-1]
    return f


class Stage1Index:
    """The shingle DB resident on the GPU."""

    def __init__(self, idx, ref_hub: np.ndarray, device: str = "cuda") -> None:
        self.E = torch.from_numpy(np.ascontiguousarray(idx.embeddings)).to(device)
        self.hub = torch.from_numpy(np.asarray(ref_hub, dtype=np.float32)).to(device)
        sid = np.asarray(idx.song_ids, dtype=np.int64)
        aid = np.asarray(idx.arrangement_ids, dtype=np.int64)
        A = int(aid.max()) + 1
        pairs, inv = np.unique(sid * A + aid, return_inverse=True)  # rank in (sid, aid) order
        self.pair = torch.from_numpy(inv.reshape(-1)).to(device)
        self.pair_sid = torch.from_numpy(pairs // A).to(device)
        self.pair_aid = torch.from_numpy(pairs % A).to(device)
        self.S = int(sid.max()) + 1
        self.s1_scale, self.s1_offset = idx.s1_scale, idx.s1_offset
        self.off = torch.from_numpy(np.asarray(idx.offsets_s, dtype=np.float64)).to(device)

    @torch.no_grad()
    def rows(self, emb: torch.Tensor, batch: int = 256):
        """[(score, pair, offset)] for raw cosine and CSLS, each (n, VOTE_K)."""
        k = min(VOTE_K, len(self.E))
        acc = ([], [], [], [])
        for s in range(0, len(emb), batch):
            raw = emb[s : s + batch] @ self.E.T
            q_hub = torch.topk(raw, HUB_K, dim=1).values.mean(dim=1, keepdim=True)
            v, i = _topk_stable(raw, k)
            acc[0].append(v), acc[1].append(i)
            raw -= 0.4 * (q_hub + self.hub[None, :])
            v, i = _topk_stable(raw, k)
            acc[2].append(v), acc[3].append(i)
            del raw
        v0, i0, v1, i1 = (torch.cat(a) for a in acc)
        return [(v.double(), self.pair[i], self.off[i]) for v, i in ((v0, i0), (v1, i1))]

    @staticmethod
    def _per_group_first(order_key: torch.Tensor, score: torch.Tensor):
        """Indices sorted by (order_key asc, score desc, position asc)."""
        o = torch.sort(score, descending=True, stable=True).indices
        return o[torch.sort(order_key[o], stable=True).indices]

    def _vote(self, rows, M: int):
        """Best offset bucket per (window, song): window, sid, aid, score, median offset, in (window, sid) order."""
        v, pair, off = rows
        n, k = v.shape
        dev = v.device
        i = torch.arange(n, device=dev)[:, None]
        m = torch.arange(M, device=dev)[None, :]
        src = i + m
        ok = src < n
        win, mm = i.expand(n, M)[ok], m.expand(n, M)[ok]
        src = src[ok]
        delta = off[src] - (mm.double() * 2.0)[:, None]
        b = torch.round(delta / 2.0).long()
        sc3 = v[src][None].expand(3, -1, -1).reshape(-1)
        d3 = delta[None].expand(3, -1, -1).reshape(-1)
        nb = torch.stack([b - 1, b, b + 1]).reshape(-1)
        nb0 = int(nb.min())
        B = int(nb.max()) - nb0 + 1
        P = len(self.pair_sid)
        key = (((win[:, None] * P + pair[src]) * B)[None].expand(3, -1, -1).reshape(-1) + (nb - nb0)) * M
        key = key + mm[:, None].expand(-1, k)[None].expand(3, -1, -1).reshape(-1)
        o = self._per_group_first(key, sc3)
        key = key[o]
        f = _starts(key)
        key, o = key[f], o[f]
        sc, dl, mi, g = sc3[o], d3[o], key % M, key // M
        gf = _starts(g)
        gid = torch.cumsum(gf, 0) - 1
        gk = g[gf]
        G = len(gk)
        Sd = torch.zeros(G, M, dtype=torch.float64, device=dev)
        Dd = torch.full((G, M), math.inf, dtype=torch.float64, device=dev)
        Sd[gid, mi] = sc
        Dd[gid, mi] = dl
        cnt = torch.isfinite(Dd).sum(1)
        tot = torch.zeros(G, dtype=torch.float64, device=dev)
        for c in range(M):
            tot = tot + Sd[:, c]
        top = torch.where(torch.isfinite(Dd), Sd, -math.inf).sort(dim=1, descending=True).values
        t3 = torch.zeros_like(tot)
        for c in range(min(3, M)):
            t3 = t3 + torch.where(torch.isfinite(top[:, c]), top[:, c], 0.0)
        Dd = Dd.sort(dim=1).values
        med = 0.5 * (Dd.gather(1, ((cnt - 1) // 2)[:, None]) + Dd.gather(1, (cnt // 2)[:, None]))[:, 0]
        w = gk // (P * B)
        pr = (gk // B) % P
        Mw = torch.clamp(n - w, max=M).double()
        c_ = cnt.double()
        score = 0.65 * (t3 / torch.clamp(c_, max=3.0)) + 0.35 * (tot / c_ * c_ / Mw)
        sid = self.pair_sid[pr]
        ws = w * self.S + sid
        o = self._per_group_first(ws, score)
        o = o[_starts(ws[o])]
        return w[o], sid[o], self.pair_aid[pr[o]], score[o], med[o]

    @torch.no_grad()
    def candidates(self, rows, M: int):
        """sid (n, TOP_K; -1 = none), aid, offset_s, s1, the Stage-1 candidates of every step i."""
        n = len(rows[0][0])
        dev = self.E.device
        vr, vc = self._vote(rows[0], M), self._vote(rows[1], M)
        raw_key = vr[0] * self.S + vr[1]
        tabs = []
        for w, sid, aid, score, med in (vr, vc):
            s1 = score
            if tabs:  # CSLS candidates report their raw-cosine vote when the song has one
                kk = w * self.S + sid
                p = torch.searchsorted(raw_key, kk).clamp(max=len(raw_key) - 1)
                s1 = torch.where(raw_key[p] == kk, vr[3][p], score)
            o = self._per_group_first(w, score)
            ws = w[o]
            first = torch.searchsorted(ws, torch.arange(n, device=dev))
            pos = torch.arange(len(o), device=dev) - first[ws]
            o, ws, pos = o[pos < TOP_K], ws[pos < TOP_K], pos[pos < TOP_K]
            t = [torch.full((n, TOP_K), -1, device=dev), torch.zeros(n, TOP_K, dtype=torch.long, device=dev),
                 torch.zeros(n, TOP_K, dtype=torch.float64, device=dev), torch.zeros(n, TOP_K, dtype=torch.float64, device=dev)]
            for dst, val in zip(t, (sid, aid, med, s1)):
                dst[ws, pos] = val[o]
            tabs.append(t)
        sid = torch.cat([tabs[0][0], tabs[1][0]], 1)
        dup = (tabs[1][0][:, :, None] == tabs[0][0][:, None, :]).any(2)
        bad = (sid < 0) | torch.cat([torch.zeros_like(dup), dup], 1)
        o = torch.sort(bad.int(), dim=1, stable=True).indices[:, :TOP_K]
        out = [torch.cat([a, b], 1).gather(1, o) for a, b in zip(*tabs)]
        out[0] = out[0].masked_fill(bad.gather(1, o), -1)
        if (self.s1_scale, self.s1_offset) != (1.0, 0.0):
            out[3] = self.s1_scale * out[3] + self.s1_offset
        return out


# --------------------------------------------------------------------------- query signals


@torch.no_grad()
def query_signals(cqt: torch.Tensor, n: int, ctx: tuple[int, ...] = (8, 16, 24)):
    """{c: ((n, 5c, 28) bass|dlnco|onset zero-padded past the end, (n,) length)} of the c-second window at every step."""
    x = cqt.clamp(min=0.0)
    F_, T = x.shape
    dev = x.device
    n5 = T // 5

    def fold(a):
        return a.reshape(a.shape[0] // 24, 24, T).mean(0).reshape(12, 2, T).mean(1)

    def pool(a):
        return a[:, : n5 * 5].reshape(a.shape[0], n5, 5).mean(2).T

    def unit(a):
        return a / (torch.linalg.vector_norm(a, dim=-1, keepdim=True) + 1e-6)

    bass = unit(pool(fold(x[:48])))
    ch = fold(x)
    on = torch.zeros_like(ch)
    on[:, 1:] = (ch[:, 1:] - ch[:, :-1]).clamp_(min=0.0)
    decay = [1.0, 0.7, 0.45, 0.25, 0.1]
    dl = torch.zeros_like(on)
    for s, w in enumerate(decay):
        dl[:, s:] += w * on[:, : T - s]
    dl5 = unit(pool(dl))
    fx = torch.zeros_like(x)
    fx[:, 1:] = (x[:, 1:] - x[:, :-1]).clamp_(min=0.0)
    edges = np.linspace(0, F_, 5, dtype=int)
    fl = torch.stack([fx[edges[b] : edges[b + 1]].mean(0) for b in range(4)])
    fl5 = pool(fl)
    # A window has no frame before its first one: that frame's onset is 0 and no decay tail enters from outside,
    # which changes only the first 5 fps frame of the dlnco and flux tracks.
    f0 = torch.arange(n, device=dev) * 50
    dl0 = sum(on[:, f0 + u] * sum(decay[: 5 - u]) for u in range(1, 5)).T / 5.0
    dl0 = unit(dl0)
    fl0 = sum(fl[:, f0 + u] for u in range(1, 5)).T / 5.0
    out = {}
    for c in ctx:
        L = 5 * c
        t = torch.arange(n, device=dev)[:, None] * HOP5 + torch.arange(L, device=dev)[None, :]
        ok = t < n5
        ln = ok.sum(1)
        t = t.clamp(max=n5 - 1)
        q = torch.cat([bass[t], dl5[t], fl5[t]], 2)
        q[:, 0, 12:24] = dl0
        q[:, 0, 24:] = fl0
        if _sig.STAGE2_ZERO_MEAN:  # signals.stage2_view of the query: bass and dlnco zero-meaned per frame
            for a in (slice(0, 12), slice(12, 24)):
                x_ = q[..., a] - q[..., a].mean(-1, keepdim=True)
                q[..., a] = x_ / (torch.linalg.vector_norm(x_, dim=-1, keepdim=True) + 1e-6)
        q *= ok[..., None]
        o = q[..., 24:]
        m = o.sum(1, keepdim=True) / ln[:, None, None]
        d = (o - m) * ok[..., None]
        sd = (d.square().sum(1, keepdim=True) / ln[:, None, None]).sqrt()
        q[..., 24:] = d / (sd + 1e-5)
        out[c] = (q, ln)
    return out


# --------------------------------------------------------------------------- Stage-2


def window_bounds(coarse_idx, rad: int, Tq, Tr):
    """Inclusive lag range (lo, hi) of signals.align_multisignal_fft for rounded 5 fps coarse offsets."""
    top = Tr - Tq
    lo = (coarse_idx - rad).clamp(min=0)
    hi = torch.minimum(top, coarse_idx + rad)
    full = hi <= lo
    return torch.where(full, 0, lo), torch.where(full, top, hi)


_FULL_NFFT = (512, 768, 1024, 1152, 1280, 1440, 1600, 1728, 2048, 2304, 2592, 3072, 4096, 6144, 8192, 12288, 16384)
_WIN_NFFT = {5: 128, 8: 144, 16: 180, 24: 225}  # window lags (<= 101) + query frames - 1 fit without wrap-around
_WIN_LAGS = 101


class RefBank:
    """Every Stage-2 reference track resident on the GPU, plus cached spectra for full-range alignments."""

    def __init__(self, get_track, n_aids: int, device: str = "cuda", batch_bytes: int = 256 << 20) -> None:
        self.dev = device
        ln, base = np.zeros(n_aids, np.int64), np.zeros(n_aids, np.int64)  # length 0 = no track
        parts, p = [], 0
        for a in range(n_aids):
            t = get_track(a)
            if t is None:
                continue
            t = _sig.stage2_view(t)
            if t.fps != QFPS:
                raise ValueError(f"arrangement {a}: Stage-2 track at {t.fps} fps, expected {QFPS}")
            x = np.concatenate([t.bass_chroma, t.dlnco, t.onset_flux], axis=1).astype(np.float32)
            ln[a], base[a] = len(x), p
            parts.append(x)
            p += len(x)
        parts.append(np.zeros((256, 28), np.float32))
        if ln.max() > _FULL_NFFT[-1]:
            raise ValueError(f"reference of {ln.max()} frames exceeds the largest transform {_FULL_NFFT[-1]}")
        self.x = torch.from_numpy(np.concatenate(parts)).to(device)
        self.len, self.base = torch.from_numpy(ln).to(device), torch.from_numpy(base).to(device)
        self.cls = torch.bucketize(self.len, torch.tensor(_FULL_NFFT, device=device)) + 1  # 0 is the windowed class
        self.batch_bytes = batch_bytes
        self._spec: dict[int, tuple[torch.Tensor, torch.Tensor, torch.Tensor]] = {}
        self.stats = {"jobs": 0, "batches": 0}

    @staticmethod
    def _spectra(x: torch.Tensor, nfft: int):
        """(N, T, 28) -> (N, 2, 12, F) pitch-time spectrum of bass and dlnco, (N, 4, F) onset spectrum."""
        x = x.transpose(1, 2)
        return torch.fft.rfft2(x[:, :24].reshape(len(x), 2, 12, -1), s=(12, nfft)), torch.fft.rfft(x[:, 24:], n=nfft)

    def _full_spec(self, k: int):
        if k not in self._spec:
            nfft = _FULL_NFFT[k - 1]
            aids = torch.nonzero((self.len > 0) & (self.cls == k))[:, 0]
            slot = torch.full_like(self.len, -1)
            slot[aids] = torch.arange(len(aids), device=self.dev)
            t = torch.arange(nfft, device=self.dev)[None]
            sp = []
            for a in aids.split(128):
                x = self.x[(self.base[a, None] + t).clamp(max=len(self.x) - 1)] * (t < self.len[a, None])[..., None]
                sp.append(self._spectra(x, nfft))
            self._spec[k] = (slot, torch.cat([a for a, _ in sp]), torch.cat([b for _, b in sp]))
        return self._spec[k]

    @torch.no_grad()
    def align(self, Q: torch.Tensor, QL: torch.Tensor, ctx: int, qi, aid, lo, hi) -> torch.Tensor:
        """Align query Q[qi[j]] (ctx seconds) with reference aid[j] over lags lo[j]..hi[j] inclusive, for every job j.

        All arguments are GPU tensors.  Returns float64 (J, 7): peak_z, combined, lag, semitone, bass, dlnco, onset;
        all zeros where the reference is shorter than the query + 2 frames."""
        J = len(qi)
        res = torch.zeros(J, 6, device=self.dev)
        live = self.len[aid] >= QL[qi] + 2
        nl = hi - lo + 1
        cls = torch.where(nl <= _WIN_LAGS, 0, self.cls[aid])
        order = torch.sort(torch.where(live, cls, 99) * (len(Q) + 1) + qi).indices
        cnt = torch.bincount(torch.where(live, cls, 99), minlength=100).tolist()
        s = 0
        for k, m in enumerate(cnt[:99]):
            if not m:
                continue
            nfft = _FULL_NFFT[k - 1] if k else _WIN_NFFT[ctx]
            for b in order[s : s + m].split(max(64, self.batch_bytes // (nfft * 24 * 4))):
                self._run(Q, k, nfft, b, qi[b], aid[b], lo[b], nl[b], QL[qi[b]], res)
                self.stats["batches"] += 1
            s += m
        self.stats["jobs"] += J
        r = res.double()
        raw = _W[0] * r[:, 1] + _W[1] * r[:, 2] + _W[2] * r[:, 3].clamp(min=0.0)
        shift = torch.where(r[:, 4] >= 6, r[:, 4] - 12, r[:, 4])  # pitch lag 0..11 = np.roll shift mod 12
        return torch.stack([r[:, 0], raw, torch.where(live, lo + r[:, 5], 0.0), torch.where(live, -shift, 0.0),
                            r[:, 1], r[:, 2], r[:, 3]], 1)

    def _run(self, Q, k, nfft, b, qi, aid, lo, nl, Tq, res) -> None:
        dev = self.dev
        uq, inv = torch.unique_consecutive(qi, return_inverse=True)
        q2, qo = self._spectra(Q[uq], nfft)
        if k:
            slot, s2, so = self._full_spec(k)
            sl = slot[aid]
            r2, ro = s2[sl], so[sl]
        else:
            t = (self.base[aid] + lo)[:, None] + torch.arange(nfft, device=dev)[None]
            r2, ro = self._spectra(self.x[t.clamp_(max=len(self.x) - 1)], nfft)
        r2 *= q2.conj_physical_()[inv]
        ro *= qo.conj_physical_()[inv]
        L = int(nl.max())
        tq, nf = Tq.float(), nl.float()
        v = torch.arange(L, device=dev)[None] < nl[:, None]
        g = torch.fft.irfft2(r2, s=(12, nfft))[..., :L]  # (J, 2, 12, L)
        del r2
        g *= (v / tq[:, None])[:, None, None]
        on = torch.fft.irfft(ro.sum(1), n=nfft)[:, :L] * (v / (tq * 4)[:, None])
        # centre before squaring: on near-silence the correlation is almost flat and mean(x^2) - mean(x)^2 cancels
        m = g.sum((2, 3)) / (nf * 12)[:, None]
        g -= m[:, :, None, None] * v[:, None, None]
        sd = torch.linalg.vector_norm(g, dim=(2, 3)) / (nf * 12).sqrt()[:, None] + 1e-5
        mo = on.sum(1) / nf
        oc = (on - mo[:, None]) * v
        so_ = torch.linalg.vector_norm(oc, dim=1) / nf.sqrt() + 1e-5
        z = torch.addcmul((oc * (_W[2] / so_)[:, None]).masked_fill(~v, -math.inf)[:, None], g[:, 0], (_W[0] / sd[:, 0])[:, None, None])
        z.addcmul_(g[:, 1], (_W[1] / sd[:, 1])[:, None, None])
        pz, flat = z.reshape(len(b), -1).max(1)
        p, l = flat // L, flat % L
        ji = torch.arange(len(b), device=dev)
        res[b] = torch.stack([pz, g[ji, 0, p, l] + m[:, 0], g[ji, 1, p, l] + m[:, 1], on[ji, l], p.float(), l.float()], 1)


# --------------------------------------------------------------------------- tracker-dependent windows


@dataclass
class CtxData:
    """Everything of one context (8/16/24 s) over the concatenated steps of all VODs."""

    ctx: int
    Q: torch.Tensor  # (N, 5 ctx, 28)
    QL: torch.Tensor  # (N,)
    sid: torch.Tensor  # (N, TOP_K) candidates, -1 = none
    aid: torch.Tensor
    off: torch.Tensor
    s1: torch.Tensor
    # Stage-2 jobs of the candidates, in tracker order
    jq: torch.Tensor = None
    jaid: torch.Tensor = None
    jcoarse: torch.Tensor = None  # nan = whole reference
    jres: torch.Tensor = None


@torch.no_grad()
def align_candidates(d: CtxData, bank: RefBank, sid_start: torch.Tensor, sid_count: torch.Tensor, sid_aids: torch.Tensor,
                     radius_s: float) -> dict[str, np.ndarray]:
    """Stage-2 of every candidate against every arrangement of its song.

    Returns per step the three best candidates as the tracker ranks them ((N, 3) arrays, -1 sid = none) and the s1 of
    each candidate slot."""
    N, K = d.sid.shape
    dev = d.sid.device
    fs = d.sid.reshape(-1)
    cnt = torch.where(fs >= 0, sid_count[fs.clamp(min=0)], 0)
    slot = torch.repeat_interleave(torch.arange(N * K, device=dev), cnt)
    first = torch.cumsum(cnt, 0) - cnt
    d.jq = slot // K
    d.jaid = sid_aids[sid_start[fs[slot]] + torch.arange(len(slot), device=dev) - first[slot]]
    own = d.jaid == d.aid.reshape(-1)[slot]
    d.jcoarse = torch.where(own, d.off.reshape(-1)[slot], math.nan)
    Tq, Tr = d.QL[d.jq], bank.len[d.jaid]
    ci = torch.round(d.jcoarse.nan_to_num(0.0) * QFPS).long()
    lo, hi = window_bounds(ci, int(round(radius_s * QFPS)), Tq, Tr)
    lo, hi = torch.where(own, lo, 0), torch.where(own, hi, Tr - Tq)
    d.jres = bank.align(d.Q, d.QL, d.ctx, d.jq, d.jaid, lo, hi)
    # best arrangement per candidate: highest peak_z, first on ties; arrangements without a track are skipped
    pz = torch.where(Tr > 0, d.jres[:, 0], -math.inf)
    o = torch.sort(pz, descending=True, stable=True).indices
    o = o[torch.sort(slot[o], stable=True).indices]
    o = o[_starts(slot[o])]
    best = torch.full((N * K,), -1, device=dev)
    best[slot[o]] = torch.where(pz[o] > -math.inf, o, -1)
    ok = best >= 0
    r, b = d.jres[best.clamp(min=0)], best.clamp(min=0)
    comb = 0.45 * d.s1.reshape(-1) + 0.45 * r[:, 1] + 0.12 * r[:, 0]
    comb = torch.where(ok, comb, -math.inf).reshape(N, K)
    rk = torch.sort(comb, dim=1, descending=True, stable=True).indices[:, :3]

    def take(a):
        return a.reshape(N, K).gather(1, rk).cpu().numpy()

    return {"sid": take(torch.where(ok, fs, -1)), "comb": take(comb), "pz": take(r[:, 0]), "lag": take(r[:, 2].long()),
            "semi": take(r[:, 3].long()), "aid": take(d.jaid[b]),
            "cand_sid": d.sid.cpu().numpy(), "cand_s1": d.s1.cpu().numpy()}


class _Chain:
    """State of one Stage3StreamTracker (one VOD, one context) over precomputed candidate scores.

    `advance` follows Stage3StreamTracker.step until it needs an alignment of the locked song that is not in the
    current speculation block; the real tracker later replays the recorded alignments and checks every key."""

    def __init__(self, lo: int, n: int, tb: dict, cfg, len_s: list, hop_s: float) -> None:
        self.lo, self.n, self.tb, self.cfg, self.len_s, self.hop = lo, n, tb, cfg, len_s, hop_s
        self.i = 0
        self.act = None  # [sid, aid, offset_s, semitone, last_t, miss]
        self.pend = -1
        self.block = None  # (i0, pred0, aid, rows[k][d])
        self.used: list[tuple] = []

    def _lock_logic(self, i, sid, pz, fin, off, semi, aid) -> None:
        c = self.cfg
        if (pz >= c.strong_lock_peak_z and fin >= c.strong_lock_score) or (
            pz >= c.confirm_lock_peak_z and fin >= c.confirm_lock_score and self.pend == sid
        ):
            self.act = [sid, aid, off, semi, i * self.hop, 0]
            self.pend = -1
        else:
            self.pend = sid if pz >= c.confirm_lock_peak_z and fin >= c.confirm_lock_score else -1

    def _free_step(self, i) -> None:
        g, t = self.lo + i, self.tb
        self._lock_logic(i, t["sid"][g][0], t["pz"][g][0], t["fin"][g], t["lag"][g][0] / QFPS, t["semi"][g][0], t["aid"][g][0])

    def advance(self, span: int, spread: int):
        """None when the VOD is finished, else the (step, aid, predicted 5 fps index) to align from."""
        t, c, hop = self.tb, self.cfg, self.hop
        while self.i < self.n:
            i = self.i
            if self.act is None:
                self._free_step(i)
                self.i += 1
                if self.act is None and self.pend == -1 and self.i < self.n:
                    # nothing pending: only the step before the next possible lock can matter
                    self.i = max(self.i, min(t["next"][self.lo + self.i] - 1 - self.lo, self.n - 1))
                continue
            sid, aid, off, semi, last_t, miss = self.act
            ts = i * hop
            pred = off + (ts - last_t)
            if pred > self.len_s[aid] + 4.0:
                self.act = None
                self._free_step(i)
                self.i += 1
                continue
            pi = int(round(pred * QFPS))
            b = self.block
            k = i - b[0] if b is not None else -1
            if b is None or b[2] != aid or k >= span or k < 0 or abs(pi - b[1] - HOP5 * k) > spread:
                return i, aid, pi
            row = b[3][k][pi - b[1] - HOP5 * k + spread]
            self.used.append((i, aid, pred, row))
            g = self.lo + i
            apz, araw, aoff, asemi = row[0], row[1], row[2] / QFPS, int(row[3])
            cs = t["cand_sid"][g]
            s1 = t["cand_s1"][g][cs.index(sid)] if sid in cs else 0.55
            acomb = 0.45 * s1 + 0.45 * araw + 0.12 * apz
            oth = [j for j in (0, 1, 2) if t["sid"][g][j] not in (sid, -1)]
            if not oth or acomb >= t["comb"][g][oth[0]]:
                top, sc = None, acomb
                sec = t["comb"][g][oth[0]] if oth else sc - 0.5
            else:
                top = oth[0]
                sc = t["comb"][g][top]
                sec = max(acomb, t["comb"][g][oth[1]]) if len(oth) > 1 else acomb
            fin = sc + 0.8 * (sc - sec)
            strong = top is not None and t["pz"][g][top] >= c.override_peak_z and fin >= c.override_score
            if not strong and asemi == semi and abs(aoff - pred) <= c.stay_offset_tol_s and apz >= c.stay_peak_z:
                self.act = [sid, aid, aoff, semi, ts, 0]
            elif not strong and miss < c.max_miss_streak:
                self.act[5] = miss + 1
            else:
                self.act, self.pend = None, -1
                if top is None:
                    self._lock_logic(i, sid, apz, fin, aoff, asemi, aid)
                else:
                    self._lock_logic(i, t["sid"][g][top], t["pz"][g][top], fin, t["lag"][g][top] / QFPS, t["semi"][g][top],
                                     t["aid"][g][top])
            self.i += 1
        return None


@torch.no_grad()
def resolve_active(data: dict[int, CtxData], tables: dict[int, dict], bank: RefBank, spans: list[tuple[int, int]], cfg,
                   hop_s: float = 2.0, span: int = 32, spread: int = 1):
    """Alignments of the locked song around its slope-1 prediction, for every (VOD, context) tracker at once.

    A locked song moves 10 frames per step, so each round aligns the next `span` steps along that diagonal (+- `spread`
    frames for offset corrections) for all waiting trackers in one batch.
    Returns ({(vod index, ctx): [(step, aid, predicted offset_s, result row)]}, rounds)."""
    dev = bank.dev
    len_s = (bank.len.double() / QFPS).tolist()
    chains = {}
    for c, tb in tables.items():
        sc = tb["comb"]
        sec = np.where(tb["sid"][:, 1] >= 0, sc[:, 1], sc[:, 0] - 0.5)
        fin = sc[:, 0] + 0.8 * (sc[:, 0] - sec)
        pz, top = tb["pz"][:, 0], tb["sid"][:, 0]
        conf = (pz >= cfg.confirm_lock_peak_z) & (fin >= cfg.confirm_lock_score)
        lock = (pz >= cfg.strong_lock_peak_z) & (fin >= cfg.strong_lock_score)
        lock[1:] |= conf[1:] & conf[:-1] & (top[1:] == top[:-1])
        N = len(lock)
        nxt = np.minimum.accumulate(np.where(lock, np.arange(N), N)[::-1])[::-1]
        t = {k: v.tolist() for k, v in tb.items()} | {"fin": fin.tolist(), "next": nxt.tolist()}
        for v, (lo, n) in enumerate(spans):
            chains[(v, c)] = _Chain(lo, n, t, cfg, len_s, hop_s)
    rad = int(round(cfg.slope1_search_radius_s * QFPS))
    waiting, rounds = dict(chains), 0
    kk = torch.arange(span, device=dev)[None, :, None]
    dd = torch.arange(-spread, spread + 1, device=dev)[None, None, :]
    while waiting:
        req: dict[int, list] = {}
        for key, ch in list(waiting.items()):
            r = ch.advance(span, spread)
            if r is None:
                del waiting[key]
            else:
                req.setdefault(key[1], []).append((ch, *r))
        for c, rs in req.items():
            d = data[c]
            x = torch.tensor([(ch.lo + i, ch.lo + ch.n, aid, pi) for ch, i, aid, pi in rs], device=dev)[:, :, None, None]
            qi = (x[:, 0] + kk).expand(-1, -1, 2 * spread + 1)
            keep = (qi < x[:, 1]).reshape(-1)
            aid = x[:, 2].expand_as(qi).reshape(-1)[keep]
            ci = (x[:, 3] + HOP5 * kk + dd).reshape(-1)[keep]
            qf = qi.reshape(-1)[keep]
            lo, hi = window_bounds(ci, rad, d.QL[qf], bank.len[aid])
            out = torch.zeros(len(keep), 7, dtype=torch.float64, device=dev)
            out[keep] = bank.align(d.Q, d.QL, c, qf, aid, lo, hi)
            rows = out.reshape(len(rs), span, 2 * spread + 1, 7).tolist()
            for (ch, i, a, pi), rw in zip(rs, rows):
                ch.block = (i, pi, a, rw)
        rounds += 1
    return {k: ch.used for k, ch in chains.items()}, rounds


# --------------------------------------------------------------------------- whole pipeline


@torch.no_grad()
def prepare_vod(s1: Stage1Index, cqt: torch.Tensor, emb: torch.Tensor, ctx: dict[int, int],
                emb_by_ctx: dict[int, torch.Tensor] | None = None) -> dict[int, tuple]:
    """{c: (Q, QL, sid, aid, off, s1)} of one VOD: query signals and Stage-1 candidates of every step and context.

    `ctx` maps window seconds to Stage-1 shingles voted; a context listed in `emb_by_ctx` votes over those embeddings
    (e.g. the 5 s fast-lock window) instead of `emb`.  Steps are the shingles of `emb`."""
    n = len(emb)
    emb_by_ctx = emb_by_ctx or {}
    rows = {}
    out = {}
    q = query_signals(cqt, n, tuple(ctx))
    for c, M in ctx.items():
        e = emb_by_ctx.get(c, emb)[:n]
        if len(e) != n:
            raise ValueError(f"context {c}: {len(e)} embeddings for {n} steps")
        key = c if c in emb_by_ctx else None
        if key not in rows:
            rows[key] = s1.rows(e)
        out[c] = (*q[c], *s1.candidates(rows[key], M))
    return out


@torch.no_grad()
def align_vods(vods: list[dict[int, tuple]], bank: RefBank, csr: tuple, cfg, hop_s: float = 2.0) -> dict:
    """Stage-2 of every step of every VOD (outputs of `prepare_vod`, same contexts): candidate alignments, then the
    locked-song alignments along each tracker's slope-1 path.  Returns host tables for `vod_tables`."""
    ctxs = list(vods[0])
    data, tables = {}, {}
    for c in ctxs:
        data[c] = CtxData(c, *(torch.cat(t) for t in zip(*(v[c] for v in vods))))
    torch.cuda.empty_cache()
    csr_t = [torch.as_tensor(a, device=bank.dev) for a in csr]
    j0 = bank.stats["jobs"]
    for c in ctxs:
        tables[c] = align_candidates(data[c], bank, *csr_t, cfg.stage2_search_radius_s)
    n_cand = bank.stats["jobs"] - j0
    spans, lo = [], 0
    for v in vods:
        n = len(v[ctxs[0]][0])
        spans.append((lo, n))
        lo += n
    used, rounds = resolve_active(data, tables, bank, spans, cfg, hop_s)
    host = {c: {k: getattr(d, k).cpu().numpy() for k in ("sid", "aid", "off", "s1", "jq", "jaid", "jcoarse", "jres")}
            for c, d in data.items()}
    return {"host": host, "used": used, "spans": spans, "rounds": rounds, "n_cand_jobs": n_cand,
            "n_locked_jobs": bank.stats["jobs"] - j0 - n_cand}


def sid_csr(idx, uuid_to_aids: dict[str, list[int]]) -> tuple[np.ndarray, np.ndarray, np.ndarray]:
    """(start, count, aids) per Stage-1 song index: the arrangements a candidate song is aligned against."""
    per_sid = [uuid_to_aids.get(idx.idx_to_canonical_id.get(s), []) for s in range(int(idx.song_ids.max()) + 1)]
    cnt = np.array([len(x) for x in per_sid], np.int64)
    return np.cumsum(cnt) - cnt, cnt, np.array([x for y in per_sid for x in y], np.int64)


def vod_tables(k: int, res: dict, names: np.ndarray, cfg) -> tuple[dict, dict]:
    """cands and align columns of VOD k of `align_vods` (the stream_replay.VodTables / tuning cache format)."""
    lo, n = res["spans"][k]
    cd, al = [], []
    for c, h in res["host"].items():
        sid = h["sid"][lo : lo + n]
        i, j = np.nonzero(sid >= 0)
        cd.append((i, np.full(len(i), c), sid[i, j], h["aid"][lo + i, j], h["off"][lo + i, j], h["s1"][lo + i, j]))
        a, b = np.searchsorted(h["jq"], [lo, lo + n])
        al.append((h["jq"][a:b] - lo, np.full(b - a, c), h["jaid"][a:b], h["jcoarse"][a:b],
                   np.full(b - a, cfg.stage2_search_radius_s), h["jres"][a:b]))
        u = res["used"][(k, c)]
        if u:
            al.append((np.array([x[0] for x in u]), np.full(len(u), c), np.array([x[1] for x in u]), np.array([x[2] for x in u]),
                       np.full(len(u), cfg.slope1_search_radius_s), np.array([x[3] for x in u])))
    i, c, sid, aid, off, s1 = (np.concatenate(x) for x in zip(*cd))
    uu, ui = np.unique(names[sid], return_inverse=True)
    cands = {"uuids": uu, "i": i.astype(np.int32), "c": c.astype(np.int8), "u": ui.astype(np.int32), "aid": aid.astype(np.int32),
             "off": off.astype(np.float64), "s1": s1.astype(np.float64)}
    i, c, aid, co, rad, r = (np.concatenate(x) for x in zip(*al))
    align = {"i": i.astype(np.int32), "c": c.astype(np.int8), "aid": aid.astype(np.int32), "coarse": co, "radius": rad,
             "score": np.stack([r[:, 1], r[:, 0], r[:, 2] / QFPS], 1), "semi": r[:, 3].astype(np.int8), "corr": r[:, 4:7]}
    return cands, align


def song_arrangements(idx) -> dict[str, list[int]]:
    """The arrangements of each song (canonical id -> arrangement ids) of a shingle index.  CPU only."""
    uuid_to_aids: dict[str, list[int]] = {}
    for s, ar in set(zip(idx.song_ids.tolist(), idx.arrangement_ids.tolist())):
        uuid_to_aids.setdefault(idx.idx_to_canonical_id[s], []).append(ar)
    return uuid_to_aids


def ref_hubness(idx) -> np.ndarray:
    """CSLS hubness of every DB shingle: mean of its top-20 cosine to a fixed 2000-shingle sample.  GPU."""
    E = idx.embeddings
    rng = np.random.default_rng(0)
    sub = torch.from_numpy(E[rng.choice(len(E), 2000, replace=False)]).cuda()
    Eg = torch.from_numpy(E).cuda()
    return np.concatenate(
        [torch.topk(Eg[i : i + 16384] @ sub.T, k=20, dim=1).values.mean(dim=1).cpu().numpy() for i in range(0, len(E), 16384)]
    )


def db_setup(idx) -> tuple[dict[str, list[int]], np.ndarray]:
    """(song_arrangements, ref_hubness) of a shingle index."""
    return song_arrangements(idx), ref_hubness(idx)
