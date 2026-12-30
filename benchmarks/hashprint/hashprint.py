"""Hashprints (T. Tsai, T. Pratzlich, M. Muller, "Known-Artist Live Song Identification Using Audio Hashprints",
IEEE TMM 2017; artifacts/benchmarks/hashprint/paper/LiveSongID_TMM17.pdf), written here from the paper.
github.com/evhub/live-song-id (a third-party replication with no license) was a reference only: no code copied.

Paper setting (section II, V-B) and what this file does:
  1. CQT, 24 bins/octave, C3 (130.81 Hz) .. C8 (4186.01 Hz) = 121 bins, log energy, 12.4 ms hop.
     Here: a direct (Brown-style) constant-Q transform on the GPU: one Hann-windowed complex kernel per bin, length
     Q*sr/f_k with Q = 1/(2^(1/24)-1), sr 22050, hop 272 samples (12.34 ms), log(energy + 1e-9).  The CQT is taken
     over 129 bins (4 quarter tones below C3 and above C8) so the 9 pitch-shifted 121-bin views are real bins.
  2. N = 64 spectro-temporal filters over w = 20 context frames: the top 64 eigenvectors of the covariance of the
     121*20-dim stacked CQT frames of the reference set (the paper: an artist's studio tracks).
  3. Delta at T = 0.992 s (80 frames), thresholded at 0; 4. 64 bits packed into one int64 per frame.
  Search: the reference is stored at +-4 quarter tones (9 hashprint sequences); per reference, the offset with the
  maximum bit agreement rate against the query; song score = max over the 9 shifts.  Downsampling B (every B-th
  hashprint of query and reference) and rescoring the top L references at B = 1 (paper III-C, V-E).

Matching is a 1-D convolution of +-1 bit sequences (64 channels): dot = 64*n - 2*hamming, so the bit agreement rate is
(1 + dot/(64 n))/2, exactly the Hamming score of the paper, computed in float32 / TF32 on the GPU (+-1 inputs are exact
in TF32 and the integer sums <= 64*n are exact in the fp32 accumulator).  The LiveSingRangeEval B = 3 pre-search runs in
float16 (fp16 output rounding, < 3e-4 in agreement); its top L = 20 per query are rescored exactly at B = 1.

  uv run python -I benchmarks/hashprint/hashprint.py covers80      # Covers80: hashprints, scores.npz, self-check
  uv run python -I benchmarks/hashprint/hashprint.py lsre ...       # LiveSingRangeEval refs + VOD windows (see --help)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/benchmarks/hashprint"
SR = 22050
HOP = 272  # 12.34 ms (paper 12.4 ms); librosa-style CQTs need a hop divisible by 2^(octaves-1) = 16 -- kept for parity
BPO = 24
FMIN = 130.81278265029931  # C3
NB = 121
PAD = 4  # quarter tones of pitch shift each way
NBX = NB + 2 * PAD  # 129 bins computed
W_CTX = 20
DELTA = 80  # 80 * 12.34 ms = 0.987 s (paper 0.992 s at 12.4 ms = 80 frames)
NBITS = 64
QUERY_S = 6.0  # paper query length
EPS = 1e-9


def decode(path, sr=SR, start=None, dur=None) -> np.ndarray:
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if dur is not None:
        cmd += ["-t", f"{dur:.3f}"]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(sr), "-"]
    return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.float32).copy()


def n_frames(n_samples: int) -> int:
    return 1 + n_samples // HOP


def n_hash(n_cqt_frames: int) -> int:
    return max(0, n_cqt_frames - (W_CTX - 1) - DELTA)


class CQT:
    """Direct constant-Q transform: frame t is centred on sample t*HOP (zero padded), bins k = 0..128 at
    FMIN * 2^((k-4)/24)."""

    def __init__(self, torch, dev):
        self.torch, self.dev = torch, dev
        Q = 1.0 / (2 ** (1 / BPO) - 1)
        f = FMIN * 2.0 ** ((np.arange(NBX) - PAD) / BPO)
        lens = np.ceil(Q * SR / f).astype(int)
        L = int(lens.max()) | 1
        K = np.zeros((2 * NBX, 1, L), np.float32)
        for k, (fk, n) in enumerate(zip(f, lens)):
            t = np.arange(n) - (n - 1) / 2
            w = np.hanning(n) / n
            o = (L - n) // 2
            K[k, 0, o : o + n] = w * np.cos(2 * np.pi * fk * t / SR)
            K[NBX + k, 0, o : o + n] = w * np.sin(2 * np.pi * fk * t / SR)
        self.K = torch.from_numpy(K).to(dev)
        self.L = L
        self.freqs = f

    def __call__(self, y: np.ndarray, chunk_frames: int = 20000):
        """(129, T) float32 log energy on the device."""
        torch = self.torch
        T = n_frames(len(y))
        x = torch.from_numpy(np.ascontiguousarray(y)).to(self.dev)
        h = self.L // 2
        x = torch.nn.functional.pad(x, (h, h + HOP))
        out = []
        with torch.no_grad():
            for t0 in range(0, T, chunk_frames):
                t1 = min(T, t0 + chunk_frames)
                seg = x[t0 * HOP : (t1 - 1) * HOP + self.L].view(1, 1, -1)
                z = torch.nn.functional.conv1d(seg, self.K, stride=HOP)[0]
                e = z[:NBX] ** 2 + z[NBX:] ** 2
                out.append(torch.log(e + EPS))
        return torch.cat(out, 1)[:, :T]


def stack_ctx(torch, c121):
    """(121, T) -> (T-19, 121*20) context vectors, frame-major within the vector (frame j, bin b) at j*121+b."""
    return c121.t().unfold(0, W_CTX, 1).permute(0, 2, 1).reshape(-1, NB * W_CTX)


class Cov:
    def __init__(self, torch, dev):
        self.torch = torch
        D = NB * W_CTX
        self.s1 = torch.zeros(D, dtype=torch.float64, device=dev)
        self.s2 = torch.zeros(D, D, dtype=torch.float64, device=dev)
        self.n = 0
        self.c = -12.0  # fixed shift before the float32 products (log energies sit around -25..0)

    def add(self, c121, step: int = 1):
        torch = self.torch
        if c121.shape[1] < W_CTX:
            return
        X = stack_ctx(torch, c121)[::step] - self.c
        if len(X) == 0:
            return
        self.s1 += X.sum(0).double()
        self.s2 += (X.t() @ X).double()
        self.n += len(X)

    def filters(self) -> np.ndarray:
        """(64, 121*20) top eigenvectors of the covariance, sign fixed so each filter's largest |coef| is positive."""
        mu = self.s1 / self.n
        S = (self.s2 / self.n - torch_outer(mu)).cpu().numpy()
        S = (S + S.T) / 2
        val, vec = np.linalg.eigh(S)
        idx = np.argsort(val)[::-1][:NBITS]
        F = vec[:, idx].T.copy()
        F *= np.sign(F[np.arange(NBITS), np.abs(F).argmax(1)])[:, None]
        return F.astype(np.float32), val[idx]


def torch_outer(v):
    return v[:, None] * v[None, :]


def hashprints(torch, cx, filt, shifts=range(2 * PAD + 1)):
    """cx (129, T) CQT; filt (64, 2420) torch -> int64 (len(shifts), T-99) packed hashprints."""
    Wt = filt.view(NBITS, W_CTX, NB).permute(0, 2, 1).contiguous()  # (64, 121, 20) conv weight
    torch.backends.cudnn.allow_tf32 = False
    out = []
    bitw = (torch.ones(NBITS, dtype=torch.int64, device=cx.device) << torch.arange(NBITS, device=cx.device))
    for s in shifts:
        c = cx[s : s + NB]
        if c.shape[1] < W_CTX + DELTA:
            out.append(torch.zeros(0, dtype=torch.int64, device=cx.device))
            continue
        F = torch.nn.functional.conv1d(c[None], Wt)[0]  # (64, T-19)
        b = (F[:, DELTA:] > F[:, :-DELTA]).long()  # (64, T-99)
        out.append((b * bitw[:, None]).sum(0))  # wraps into the sign bit for bit 63: fine for int64 storage
    return torch.stack(out) if len(set(len(o) for o in out)) == 1 else out


def unpack_pm1(torch, h, dtype=None):
    """int64 (..., n) -> (..., 64, n) +-1 (float32 by default: exact in TF32 and in the fp32 accumulator)."""
    dtype = dtype or torch.float32
    k = torch.arange(NBITS, device=h.device)
    b = (h[..., None, :] >> k[:, None]) & 1
    return (b * 2 - 1).to(dtype)


def best_agreement(torch, refs_pm1, q_pm1, qchunk=512):
    """refs_pm1 (R, 64, L) +-1, q_pm1 (Q, 64, n) -> (Q, R) max over offsets of the bit agreement rate (query fully
    inside the reference).  TF32 convolution: +-1 inputs are exact and the sums (<= 64 n) are exact in fp32."""
    n = q_pm1.shape[-1]
    torch.backends.cudnn.allow_tf32 = True
    out = []
    for i in range(0, len(q_pm1), qchunk):
        y = torch.nn.functional.conv1d(refs_pm1, q_pm1[i : i + qchunk])  # (R, q, L-n+1)
        out.append(y.amax(-1).t())
    torch.backends.cudnn.allow_tf32 = False
    return (1 + torch.cat(out) / (NBITS * n)) / 2


# =========================================================================== Covers80


def covers80_ctx():
    sys.path.insert(0, str(ROOT / "benchmarks/covers80"))
    import run as C  # numpy helpers of the covers80 harness

    return C


def cmd_covers80(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    dev = torch.device("cuda")
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    C = covers80_ctx()
    T = C.tracks()
    d = C.EMB / "hashprint"
    d.mkdir(parents=True, exist_ok=True)
    cq = CQT(torch, dev)
    t0 = time.perf_counter()
    cqts = []
    for t in T:
        y = decode(t["path"])
        cqts.append(cq(y).half())
    t_cqt = time.perf_counter() - t0
    print(f"cqt: {len(cqts)} tracks, {sum(c.shape[1] for c in cqts)} frames, {t_cqt:.1f} s", flush=True)

    def learn(ids):
        cv = Cov(torch, dev)
        for i in ids:
            cv.add(cqts[i][PAD : PAD + NB].float())
        return cv.filters()

    stats = dict(device=torch.cuda.get_device_name(0), torch=torch.__version__, sr=SR, hop=HOP, bins=NB, bpo=BPO,
                 fmin_hz=FMIN, context_frames=W_CTX, delta_frames=DELTA, bits=NBITS, shifts_quarter_tones=PAD,
                 query_s=QUERY_S, clips_per_query=a.clips, downsample=1, cqt_wall_s=t_cqt)
    scores = {}
    hp_all = {}
    for proto, ids in (("p160", range(160)), ("p80", range(80, 160))):
        t1 = time.perf_counter()
        F, ev = learn(ids)
        np.save(d / f"filters_{proto}.npy", F)
        Ft = torch.from_numpy(F).to(dev)
        H = [hashprints(torch, c.float(), Ft) for c in cqts]  # (9, n) each
        hp_all[proto] = H
        nq = n_hash(int(round(QUERY_S * SR / HOP)) + 1)  # hashprints of a 6 s clip
        qids = list(range(160)) if proto == "p160" else list(range(80))
        rids = list(range(160)) if proto == "p160" else list(range(80, 160))
        clips = []
        for i in qids:
            h = H[i][PAD]
            st = np.linspace(0, len(h) - nq, a.clips).round().astype(int)
            clips.append(torch.stack([h[s : s + nq] for s in st]))
        Qpm = unpack_pm1(torch, torch.cat(clips))  # (nQ*clips, 64, nq)
        M = torch.zeros(len(qids) * a.clips, len(rids))
        for j, r in enumerate(rids):
            M[:, j] = best_agreement(torch, unpack_pm1(torch, H[r]), Qpm).amax(1).cpu()
        S = M.view(len(qids), a.clips, len(rids)).mean(1).numpy()
        scores[proto] = S
        bits = unpack_pm1(torch, torch.cat([h[PAD] for h in H])[::7], torch.float32)  # every 7th frame
        bal = ((bits + 1) / 2).mean(1)
        cc = torch.corrcoef(bits)
        off = cc[~torch.eye(NBITS, dtype=torch.bool, device=dev)].abs()
        stats[f"{proto}_filters_from"] = f"tracks {min(ids)}..{max(ids)} ({len(ids)})"
        stats[f"{proto}_bit_balance_min_max"] = [float(bal.min()), float(bal.max())]
        stats[f"{proto}_bit_abs_corr_mean_max"] = [float(off.mean()), float(off.max())]
        stats[f"{proto}_top_eigen"] = [float(x) for x in ev[:4]]
        stats[f"{proto}_wall_s"] = time.perf_counter() - t1
        print(proto, "bit balance", stats[f"{proto}_bit_balance_min_max"], "|corr| mean/max",
              stats[f"{proto}_bit_abs_corr_mean_max"], f"{stats[f'{proto}_wall_s']:.1f} s", flush=True)
    # p160 matrix: diagonal (self) is excluded by the ranker.  p80 matrix: list1 queries x list2 refs.
    stats["embed_wall_s"] = time.perf_counter() - t0
    stats["peak_gpu_alloc_mib"] = torch.cuda.max_memory_allocated() / 2**20
    stats["native"] = (f"{a.clips} evenly spaced {QUERY_S:g} s clips of the query; each clip: max bit agreement over "
                       "reference offsets and 9 pitch shifts (paper search, B = 1); track score = mean over clips")
    stats["selfcheck"] = selfcheck(torch, dev, cq, T, hp_all["p160"], np.load(d / "filters_p160.npy"), a.clips)
    C.save_scores("hashprint", {"native": {"p160": scores["p160"], "p80": scores["p80"]}}, stats)


def selfcheck(torch, dev, cq, T, H, F, _clips):
    """Each track's middle 6 s, re-decoded alone, at -12 dB gain plus white noise at 10 dB SNR, searched against the
    160 clean reference hashprint sets: the track itself should rank first."""
    rng = np.random.default_rng(0)
    Ft = torch.from_numpy(F).to(dev)
    qs = []
    for i, t in enumerate(T):
        n = H[i].shape[1] + (W_CTX - 1) + DELTA
        mid = (n // 2) * HOP / SR
        y = decode(t["path"], start=max(0.0, mid - QUERY_S / 2), dur=QUERY_S)
        y = 0.25 * y
        p = float(np.mean(y**2)) + 1e-12
        y = y + rng.normal(0, math.sqrt(p / 10), len(y)).astype(np.float32)
        h = hashprints(torch, cq(y), Ft, shifts=[PAD])[0]
        qs.append(h)
    nq = min(len(h) for h in qs)
    Qpm = unpack_pm1(torch, torch.stack([h[:nq] for h in qs]))
    M = torch.stack([best_agreement(torch, unpack_pm1(torch, H[r]), Qpm).amax(1) for r in range(160)], 1).cpu().numpy()
    r = np.array([1 + (M[q] > M[q, q]).sum() + (M[q] == M[q, q]).sum() - 1 for q in range(160)])
    own = np.diag(M)
    other = np.where(np.eye(160, dtype=bool), -np.inf, M)
    out = dict(desc="middle 6 s at -12 dB + white noise 10 dB SNR vs 160 clean refs (p160 filters)",
               p_at_1=float((r == 1).mean()), mean_rank=float(r.mean()), own_agreement_median=float(np.median(own)),
               best_other_agreement_median=float(np.median(other.max(1))),
               other_agreement_median=float(np.median(other[np.isfinite(other)])))
    print("selfcheck", out, flush=True)
    return out


# =========================================================================== LiveSingRangeEval (same-db-baselines)

SAME = Path(os.environ.get("LC_BENCH_ARTIFACTS", ROOT / "artifacts/benchmarks/same-db-baselines"))
LCACHE = SAME / "models/hashprint/cache"  # read by benchmarks/same-db-baselines/run.py native (EXTERNAL["hashprint"])
VODS = {"3TCowdo4WN4": "A1", "8Xlc9NOKjMY": "A2", "y6AVt4Q3aCg": "test"}
VOD_AUDIO = ROOT / "data/demo_vods"
NAT = ((6.0, 3.0), (20.0, 5.0))  # (window s, hop s): the paper's 6 s query; a 20 s window as the second set
B_DOWN = 3  # paper III-C downsampling for the pre-search
L_TOP = 20  # rescored at B = 1 per query (the paper gives no L for its rescoring; our choice)


def vod_starts(dur, win_s, hop_s):
    """Window starts (s) of benchmarks/same-db-baselines/run.py: every hop_s, plus one flush with the end."""
    last = max(0.0, dur - win_s)
    st = np.arange(0, last + 1e-6, hop_s)
    if st[-1] < last:
        st = np.append(st, last)
    return st


def _gpu(a):
    import torch

    torch.backends.cuda.matmul.allow_tf32 = False
    torch.backends.cudnn.allow_tf32 = False
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.max_gib * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    return torch, torch.device("cuda")


def lsre_refs(a, torch, dev, refs):
    """CQT of every reference file (whole opus), filters from their covariance, 9-shift hashprints -> refs_hp.npy."""
    from concurrent.futures import ThreadPoolExecutor

    keys = {}
    for r in refs:
        keys.setdefault(r["key"], r["opus"])
    ks = sorted(keys)
    cq = CQT(torch, dev)
    t0 = time.perf_counter()
    cqts, cv = [], Cov(torch, dev)
    with ThreadPoolExecutor(a.decoders) as ex:
        for i, y in enumerate(ex.map(lambda k: decode(keys[k]), ks)):
            c = cq(y)
            for f0 in range(0, c.shape[1], 20000):  # contexts starting at f0..f0+19999 (bounded GPU memory)
                cv.add(c[PAD : PAD + NB, f0 : f0 + 20000 + W_CTX - 1])
            cqts.append(c.half().cpu())
            if (i + 1) % 200 == 0:
                print(f"cqt {i + 1}/{len(ks)} {time.perf_counter() - t0:.0f}s", flush=True)
    t_cqt = time.perf_counter() - t0
    F, ev = cv.filters()
    np.save(LCACHE / "filters.npy", F)
    Ft = torch.from_numpy(F).to(dev)
    H, lens = [], []
    for c in cqts:
        h = hashprints(torch, c.to(dev).float(), Ft)
        h = h if isinstance(h, torch.Tensor) else torch.zeros(2 * PAD + 1, 0, dtype=torch.int64)
        H.append(h.cpu())
        lens.append(h.shape[1])
    Hc = torch.cat(H, 1).numpy()
    bits = unpack_pm1(torch, torch.from_numpy(Hc[PAD, ::37]).to(dev))
    bal = ((bits + 1) / 2).mean(1)
    cc = torch.corrcoef(bits)
    off = cc[~torch.eye(NBITS, dtype=torch.bool, device=dev)].abs()
    np.save(LCACHE / "refs_hp.npy", Hc)
    st = dict(keys=ks, lens=lens, frames=int(sum(c.shape[1] for c in cqts)), cqt_wall_s=t_cqt,
              wall_s=time.perf_counter() - t0, filters_from=f"all {len(ks)} reference files (shift 0)",
              top_eigen=[float(x) for x in ev[:4]], bit_balance_min_max=[float(bal.min()), float(bal.max())],
              bit_abs_corr_mean_max=[float(off.mean()), float(off.max())])
    (LCACHE / "refs_hp.json").write_text(json.dumps(st))
    print("refs", {k: v for k, v in st.items() if k not in ("keys", "lens")}, flush=True)


def lsre_vod(torch, dev, vid):
    F = torch.from_numpy(np.load(LCACHE / "filters.npy")).to(dev)
    y = decode(VOD_AUDIO / f"{vid}.opus")
    c = CQT(torch, dev)(y)
    h = hashprints(torch, c, F, shifts=[PAD])[0].cpu().numpy()
    np.save(LCACHE / f"vod_{vid}_hp.npy", h)
    np.save(LCACHE / f"vod_{vid}_nframes.npy", np.array([c.shape[1]]))


def lsre_search(a, torch, dev, vid, win_s, hop_s, deadline):
    """B = 3 pre-search of every window against every reference (resumable per query batch), then B = 1 rescoring of
    each query's top L_TOP reference files; writes nat_<vid>_<win>_<hop>.npz (arr_d = 1 - agreement)."""
    tag = f"{vid}_{int(win_s)}_{int(hop_s)}"
    meta = json.loads((LCACHE / "refs_hp.json").read_text())
    ks, lens = meta["keys"], np.array(meta["lens"])
    Hc = np.load(LCACHE / "refs_hp.npy", mmap_mode="r")
    hv = np.load(LCACHE / f"vod_{vid}_hp.npy")
    T = int(np.load(LCACHE / f"vod_{vid}_nframes.npy")[0])
    dur = (T - 1) * HOP / SR
    st = vod_starts(dur, win_s, hop_s)
    nq = n_hash(int(round(win_s * SR / HOP)) + 1)
    f0 = np.minimum(np.round(st * SR / HOP).astype(int), len(hv) - nq)
    Qh = np.stack([hv[f : f + nq] for f in f0])  # (W, nq)
    # ---- downsampled references: each file's every B-th hashprint from its own start
    off = np.concatenate([[0], np.cumsum(lens)])
    sel = np.concatenate([off[i] + np.arange(0, lens[i], B_DOWN) for i in range(len(ks))])
    seg = np.concatenate([np.full(len(range(0, lens[i], B_DOWN)), i) for i in range(len(ks))])
    pos = np.concatenate([np.arange(len(range(0, lens[i], B_DOWN))) for i in range(len(ks))])
    lenb = np.array([len(range(0, n, B_DOWN)) for n in lens])
    nqb = len(range(0, nq, B_DOWN))
    valid = pos + nqb <= lenb[seg]
    Hd = torch.from_numpy(np.ascontiguousarray(Hc[:, sel]))  # (9, Nd) int64 on CPU
    seg_t = torch.from_numpy(seg).to(dev)
    valid_t = torch.from_numpy(valid).to(dev)
    Nd = Hd.shape[1]
    part = LCACHE / f"part_{tag}"
    part.mkdir(exist_ok=True)
    qb, Lc = a.qbatch, a.chunk
    t0 = time.perf_counter()
    for b0 in range(0, len(Qh), qb):
        fp = part / f"{b0:06d}.npy"
        if fp.exists():
            continue
        if time.time() > deadline:
            return False
        q = unpack_pm1(torch, torch.from_numpy(Qh[b0 : b0 + qb, ::B_DOWN]).to(dev), torch.float16)  # (q, 64, nqb)
        best = torch.full((len(q), len(ks)), -1e9, device=dev)
        for s in range(2 * PAD + 1):
            for c0 in range(0, Nd, Lc):
                c1 = min(Nd, c0 + Lc)
                x = unpack_pm1(torch, Hd[s, c0 : min(Nd, c1 + nqb - 1)].to(dev), torch.float16)
                if x.shape[-1] < nqb:
                    continue
                y = torch.nn.functional.conv1d(x[None], q)[0].float()  # (q, n_out)
                n_out = y.shape[1]
                y.masked_fill_(~valid_t[c0 : c0 + n_out][None], -1e9)
                best.scatter_reduce_(1, seg_t[c0 : c0 + n_out][None].expand(len(q), -1), y, "amax")
        np.save(fp, ((1 + best / (NBITS * nqb)) / 2).cpu().numpy().astype(np.float32))
        print(f"{tag} B={B_DOWN} queries {b0 + len(q)}/{len(Qh)} {time.perf_counter() - t0:.0f}s", flush=True)
    A3 = np.concatenate([np.load(part / f"{b0:06d}.npy") for b0 in range(0, len(Qh), qb)])  # (W, files)
    A3[A3 < 0] = -np.inf  # no valid offset (reference shorter than the window)
    # ---- B = 1 rescoring of each query's top L_TOP files
    torch.backends.cudnn.allow_tf32 = True
    top = np.argsort(-A3, 1)[:, :L_TOP]
    A = A3.copy()
    Qpm_all = torch.from_numpy(Qh)
    rp = part / "rescore.npz"  # resumable: rescored values and the files done so far
    done = set()
    if rp.exists():
        z = np.load(rp)
        A, done = z["A"], set(z["done"].tolist())
    t1 = time.perf_counter()
    for n_k, k in enumerate(np.unique(top)):
        if k in done:
            continue
        if time.time() > deadline:
            np.savez(rp, A=A, done=np.array(sorted(done), np.int64))
            torch.backends.cudnn.allow_tf32 = False
            return False
        done.add(int(k))
        if n_k % 200 == 0:
            print(f"{tag} rescoring file {n_k}/{len(np.unique(top))} {time.perf_counter() - t1:.0f}s", flush=True)
        qi = np.nonzero((top == k).any(1))[0]
        if lens[k] < nq:
            A[qi, k] = -np.inf
            continue
        r = unpack_pm1(torch, torch.from_numpy(np.ascontiguousarray(Hc[:, off[k] : off[k + 1]])).to(dev))  # (9, 64, n)
        for i in range(0, len(qi), 64):
            qq = unpack_pm1(torch, Qpm_all[qi[i : i + 64]].to(dev))
            A[qi[i : i + 64], k] = best_agreement(torch, r, qq).amax(1).cpu().numpy()
    torch.backends.cudnn.allow_tf32 = False
    refs = json.loads((SAME / "shared/refs.json").read_text())
    ki = {k: i for i, k in enumerate(ks)}
    cols = np.array([ki[r["key"]] for r in refs])
    D = (1 - A[:, cols]).astype(np.float32)
    D[~np.isfinite(D)] = np.inf
    np.savez(LCACHE / f"nat_{tag}.npz", starts=st, arr_ids=np.array([r["arr_id"] for r in refs]), arr_d=D,
             agree_b3=A3[:, cols].astype(np.float32))
    print(f"{VODS[vid]} {win_s:.0f}/{hop_s:.0f}: {len(st)} windows, {nq} hashprints ({nqb} at B={B_DOWN}), "
          f"{len(np.unique(top))} files rescored, median top-1 agreement {np.median(A.max(1)):.4f}", flush=True)
    return True


def cmd_lsre(a):
    torch, dev = _gpu(a)
    LCACHE.mkdir(parents=True, exist_ok=True)
    deadline = time.time() + a.max_min * 60
    refs = json.loads((SAME / "shared/refs.json").read_text())
    if not (LCACHE / "refs_hp.npy").exists():
        lsre_refs(a, torch, dev, refs)
    for vid in VODS:
        if not (LCACHE / f"vod_{vid}_hp.npy").exists():
            lsre_vod(torch, dev, vid)
    for win_s, hop_s in NAT:
        for vid in VODS:
            if (LCACHE / f"nat_{vid}_{int(win_s)}_{int(hop_s)}.npz").exists():
                continue
            if not lsre_search(a, torch, dev, vid, win_s, hop_s, deadline):
                raise SystemExit("STOP: time budget reached; rerun to resume")
    print("peak alloc MiB", torch.cuda.max_memory_allocated() / 2**20)


def _stat(v):
    return {"median_ms": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def cmd_cost(a):
    """CPU one-thread torch cost of one 6 s window (audio in RAM -> 388 hashprints at shift 0): CQT and hashing timed
    separately and end to end, a.runs rounds alternating; GPU search time per window from the LSRE run logs is not
    re-measured here.  Writes same-db-baselines results/hashprint/cost.json."""
    import torch

    torch.set_num_threads(1)
    dev = torch.device("cpu")
    F = torch.from_numpy(np.load(LCACHE / "filters.npy"))
    cq = CQT(torch, dev)
    y = decode(VOD_AUDIO / "3TCowdo4WN4.opus", start=600.0, dur=QUERY_S)
    c0 = cq(y)
    h0 = hashprints(torch, c0, F, shifts=[PAD])[0]
    t = {"full": [], "cqt": [], "hash": []}
    for _ in range(a.runs):
        t0 = time.perf_counter(); hashprints(torch, cq(y), F, shifts=[PAD]); t["full"].append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); cq(y); t["cqt"].append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); hashprints(torch, c0, F, shifts=[PAD]); t["hash"].append((time.perf_counter() - t0) * 1e3)
    st = {k: _stat(v) for k, v in t.items()}
    f = lambda k: f"{st[k]['median_ms']:.1f} ms ({st[k]['min']:.1f}-{st[k]['max']:.1f}, n={st[k]['n']})"  # noqa: E731
    meta = json.loads((LCACHE / "refs_hp.json").read_text())
    nbytes = sum(meta["lens"]) * (2 * PAD + 1) * 8
    out = {"runs": a.runs, "filters": NBITS, "filter_dims": NB * W_CTX, "filter_coefs": NBITS * NB * W_CTX,
           "cqt_kernel_elems": int(cq.K.numel()), "hashprints_per_window": int(len(h0)), "cpu1_6s": st["full"],
           "cpu1_6s_cqt_only": st["cqt"], "cpu1_6s_hash_only": st["hash"], "torch": torch.__version__,
           "ref_hashprint_bytes": nbytes,
           "lines": [f"hashprint: {NBITS} filters x {NB * W_CTX} dims ({NB} CQT bins x {W_CTX} frames) = "
                     f"{NBITS * NB * W_CTX:,} coefficients (+{cq.K.numel() / 1e6:.2f}M CQT kernel elems), 64 bits per "
                     f"12.3 ms frame; per 6 s window ({len(h0)} hashprints), torch CPU one thread: {f('full')} "
                     f"(CQT {f('cqt')}, filters + delta {f('hash')}).",
                     "hashprint-native search (not on CPU): against 1376 arrangements' 9 pitch-shifted hashprint "
                     "sequences, GPU (RTX 4070 Ti) B=3 pre-search about 50 ms per 6 s window and 120 ms per 20 s window, "
                     "plus the B=1 rescoring of the top 20 (about 0.05 s per 6 s window, 0.3 s per 20 s window); wall times from the LSRE run logs, one run, GPU shared with the host.",
                     f"Reference DB: {sum(meta['lens']):,} hashprints x 9 shifts x 8 bytes = {nbytes / 1e9:.2f} GB."]}
    d = ROOT / "benchmarks/same-db-baselines/results/hashprint"
    d.mkdir(parents=True, exist_ok=True)
    (d / "cost.json").write_text(json.dumps(out, indent=1))
    print("\n".join(out["lines"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    p = sub.add_parser("covers80")
    p.add_argument("--clips", type=int, default=10)
    p.add_argument("--max-gib", type=float, default=4.0)
    p = sub.add_parser("lsre")
    p.add_argument("--max-gib", type=float, default=4.0)
    p.add_argument("--max-min", type=float, default=8.5, help="stop starting new query batches after this")
    p.add_argument("--decoders", type=int, default=8)
    p.add_argument("--qbatch", type=int, default=512)
    p.add_argument("--chunk", type=int, default=131072)
    p = sub.add_parser("cost")
    p.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    {"covers80": cmd_covers80, "lsre": cmd_lsre, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
