"""Covers80 (Ellis 2007): live-caught v0.7.2's encoder (the v0.6.0 weights, which v0.7.2 ships unchanged) and five public version-matching models (CLEWS, CQTNet, DVINet+,
CoverHunterC, ByteCover2x; Sony's Zenodo bundle 15045900, the same checkpoints as benchmarks/same-db-baselines) scored
under one protocol.  Method, results and caveats: benchmarks/covers80/README.md.

Covers80 is 80 songs x 2 versions (coversongs/covers32k/list1.list and list2.list, line i of both = song i).  Every
model's score matrix is 160 x 160; two protocols read it:
  p160  every track queries the other 159 (one relevant item each; ByteCover/CoverHunter's "all pairs")
  p80   the 80 list1 tracks query the 80 list2 tracks (one relevant item each)
MAP = mean(1/rank), MR1 = mean rank of the cover, P@1 = share of queries whose cover ranks first.  A tie with the
cover counts against it (rank = 1 + #better + #tied).

Track-level rules (score of query q against reference r):
  native    the model's own distance over its own shingles (CLEWS test.py: L s shingles at 5 s hop, query embeddings
            in float16, model.distances with its default reduction; CLEWS nsqeuc + bpwr-5, the others cos + min)
  maxcos    max cosine over all window pairs (every windowed model; our 8 s / 2 s windows, the baselines' native shingles)
  meanpool  cosine of the L2-normalised means of the L2-normalised window embeddings
  s1_m{1,5,9}  ours only: the v0.7.2 pipeline's Stage-1 (gpu_batch.Stage1Index: raw cosine + CSLS top-15 rows,
            offset-consistent votes over M consecutive 2 s steps, top-6 songs per step) with every query step run
            against an index of the reference tracks; score = the best Stage-1 score r reaches in any step's top 6.
            References no step proposes rank after the proposed ones, by maxcos.  M = CTX of 8/16/24 s.

Two environments.  Our encoder runs in the repo env; the baselines run in the uv project of
benchmarks/same-db-baselines (torch 2.3.1+cu121) with its converted weights-only state dicts.  The audio is
untrusted, so every command runs with python -I and takes its paths from here or the arguments.

  B="uv run --project benchmarks/same-db-baselines python -I"
  uv run python -I benchmarks/covers80/run.py score                     # needs only results/ (no GPU, no audio)
  # full rerun:
  uv run python -I benchmarks/covers80/run.py fetch                     # covers80.tgz, sha256-checked, safe extract
  uv run python -I benchmarks/covers80/run.py embed-ours                # resumable; reruns finish the rest
  uv run python -I benchmarks/covers80/run.py rank --model ours
  $B benchmarks/covers80/run.py embed --model M                         # M in clews cqtnet dvinetp coverhunterc bytecover2x
  $B benchmarks/covers80/run.py rank --model M
  uv run python -I benchmarks/covers80/run.py score
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"  # committed: per-query ranks of every rule and protocol, cost (read by `score`)
ART = Path(os.environ.get("LC_COVERS80_ARTIFACTS", ROOT / "artifacts/benchmarks/covers80"))  # gitignored
AUDIO = ART / "audio"  # extracted tarball (untrusted data)
EMB = ART / "emb"  # per-model, per-track embeddings and the final score matrices
URL = "http://labrosa.ee.columbia.edu/projects/coversongs/covers80/covers80.tgz"
TGZ_SHA = "95963c5b8f3c2d81c3f6d6535de72b95d9efe355802a821933b4f7fe02d0b8c4"
TGZ_BYTES = 163630117
BASE = ROOT / "artifacts/benchmarks/same-db-baselines"  # read only: clews repo + converted state dicts
REPO = BASE / "clews-repo"
MODEL = ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0.pt"
MODEL_SHA = "b3ee69c169a85ebc478b9d39f7babbb8c9a4bed3d7ba9cbcb7f8d6d73de7d850"
SR = 16000
QSHOP = 5.0  # CLEWS test.py qshop default
MAXLEN = 600.0  # CLEWS test.py maxlen (s)
CTX = {8: 1, 16: 5, 24: 9}  # stream_replay.CTX: context seconds -> M steps
BASELINES = {  # benchmarks/same-db-baselines/models.json: shingle length L (s), pads, zdim
    "clews": dict(label="CLEWS", L=20.0, zdim=1024, pad="repeat", gfpad="repeat", bs=16),
    "cqtnet": dict(label="CQTNet", L=150.0, zdim=300, pad="zeros", gfpad="zeros", bs=8),
    "dvinetp": dict(label="DVINet+", L=150.0, zdim=512, pad="zeros", gfpad="zeros", bs=4),
    "coverhunterc": dict(label="CoverHunterC", L=20.0, zdim=128, pad="repeat", gfpad="repeat", bs=16),
    "bytecover2x": dict(label="ByteCover2x", L=150.0, zdim=1536, pad="repeat", gfpad="zeros", bs=4),
}
# Models embedded by their own scripts (own envs): Re-MOVE = benchmarks/remove/remove.py covers80 (python 3.8,
# tensorflow-cpu), hashprint = benchmarks/hashprint/hashprint.py covers80.  Both write emb/<model>/scores.npz here.
EXTERNAL = {"remove": "Re-MOVE (setlist_id)", "hashprint": "hashprint (Tsai 2017)"}
LABELS = {"ours": "live-caught v0.7.2",  # v0.7.2 ships the v0.6.0 encoder weights unchanged (README "Release Assets (v0.7.2)")
          "B3": "live-caught v0.8.0-pre.2",  # released from artifacts/gate1/B3_step15000.pt, same weights
          **{k: v["label"] for k, v in BASELINES.items()}, **EXTERNAL}
ORDER = ["ours", *BASELINES, *EXTERNAL]
# Published Covers80 numbers (MAP, MR1, protocol, source).  Different checkpoints from the ones run here: these are the
# papers' own models (SHS100K-trained); the Zenodo checkpoints run here are DiscogsVI-trained.
PUBLISHED = [  # (model, MAP, MR1, protocol, source paper + table); each checked against the PDF
    ("CQTNet", 0.840, 3.85, "160 all-pairs", "ByteCover3 arXiv 2303.11692 Table 1; CoverHunter arXiv 2306.09025 Table I"),
    ("ByteCover", 0.906, 3.54, "160 all-pairs", "ByteCover3 arXiv 2303.11692 Table 1; CoverHunter arXiv 2306.09025 Table I"),
    ("ByteCover2-1536", 0.928, 3.23, "160 all-pairs", "ByteCover3 arXiv 2303.11692 Table 1; CoverHunter arXiv 2306.09025 Table I"),
    ("ByteCover3", 0.927, 3.32, "160 all-pairs", "ByteCover3 arXiv 2303.11692 Table 1"),
    ("CoverHunter-128", 0.926, 3.78, "160, MIREX", "CoverHunter arXiv 2306.09025 Table I"),
    ("Hakala 2024", 0.641, 9.6, "unstated", "Hakala et al. EUSIPCO 2024 Table II (Covers80, Basic)"),
]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


def tracks() -> list[dict]:
    """The 160 tracks: list1 (ids 0-79) then list2 (80-159); clique = song directory, line i of both lists."""
    d = AUDIO / "coversongs/covers32k"
    l1, l2 = ((d / f"list{k}.list").read_text().split() for k in (1, 2))
    assert len(l1) == len(l2) == 80, (len(l1), len(l2))
    out = []
    for lst, names in ((1, l1), (2, l2)):
        for i, n in enumerate(names):
            song = n.split("/")[0]
            assert song == (l1 if lst == 2 else l2)[i].split("/")[0], f"line {i}: lists disagree"
            p = (d / f"{n}.mp3").resolve()
            assert p.is_relative_to(d.resolve()) and p.is_file(), p
            out.append(dict(id=len(out), list=lst, song=song, clique=i, path=str(p)))
    return out


# =========================================================================== fetch (repo env)


def cmd_fetch(_a) -> None:
    import tarfile
    import urllib.request

    dl = ART / "download"
    dl.mkdir(parents=True, exist_ok=True)
    tgz = dl / "covers80.tgz"
    if not tgz.exists():
        urllib.request.urlretrieve(URL, tgz)
    assert tgz.stat().st_size == TGZ_BYTES and sha256(tgz) == TGZ_SHA, "covers80.tgz sha256 mismatch"
    if (AUDIO / "coversongs/covers32k/list1.list").exists():
        print("already extracted:", AUDIO)
        return
    AUDIO.mkdir(parents=True, exist_ok=False)
    with tarfile.open(tgz) as t:
        for m in t.getmembers():
            assert (m.isfile() or m.isdir()) and not m.name.startswith("/") and ".." not in Path(m.name).parts, m.name
        t.extractall(AUDIO, filter="data")
    print("extracted to", AUDIO, "tracks", len(tracks()))


# =========================================================================== shared numpy rules


def unit(x: np.ndarray) -> np.ndarray:
    return x / np.maximum(np.linalg.norm(x, axis=-1, keepdims=True), 1e-12)


def window_rules(embs: list[np.ndarray]) -> dict[str, np.ndarray]:
    """maxcos and meanpool 160 x 160 score matrices (higher = closer) from per-track window embeddings."""
    E = [unit(e.astype(np.float32)) for e in embs]
    cat = np.concatenate(E)
    starts = np.cumsum([0] + [len(e) for e in E[:-1]])
    n = len(E)
    mx = np.zeros((n, n), np.float32)
    for q in range(n):
        s = E[q] @ cat.T  # (Sq, total)
        mx[q] = np.maximum.reduceat(s.max(0), starts)
    P = unit(np.stack([e.mean(0) for e in E]))
    return {"maxcos": mx, "meanpool": P @ P.T}


def save_scores(model: str, scores: dict[str, dict[str, np.ndarray]], stats: dict) -> None:
    """scores[rule] = {"p160": (160,160), "p80": (80,80) list1 x list2}."""
    d = EMB / model
    flat = {f"{r}__{p}": m for r, ps in scores.items() for p, m in ps.items()}
    np.savez(d / "scores.npz", **flat)
    (d / "stats.json").write_text(json.dumps(stats, indent=1))
    print("wrote", d / "scores.npz", sorted(flat))


def both(m160: np.ndarray) -> dict[str, np.ndarray]:
    return {"p160": m160, "p80": m160[:80, 80:]}


class Guard:
    """Stops the run (resumable) when the peak torch allocation passes max_gib or the wall time passes max_min."""

    def __init__(self, torch, max_gib: float, max_min: float) -> None:
        self.torch, self.max_gib, self.max_min, self.t0 = torch, max_gib, max_min, time.perf_counter()
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, max_gib / total))  # hard cap: OOM rather than overshoot
        torch.cuda.reset_peak_memory_stats()

    def peak_gib(self) -> float:
        return self.torch.cuda.max_memory_allocated() / 2**30

    def __call__(self, where: str) -> None:
        el = (time.perf_counter() - self.t0) / 60
        if self.peak_gib() > self.max_gib or el > self.max_min:
            raise SystemExit(f"STOP at {where}: peak alloc {self.peak_gib():.2f} GiB (limit {self.max_gib}), wall "
                             f"{el:.1f} min (limit {self.max_min}); rerun to resume from the cached tracks")


def merge_stats(d: Path, run: dict) -> dict:
    """Accumulate embedding wall time / peak over resumed chunks."""
    p = d / "embed_runs.json"
    runs = json.loads(p.read_text()) if p.exists() else []
    runs.append(run)
    p.write_text(json.dumps(runs, indent=1))
    return {"embed_wall_s": sum(r["wall_s"] for r in runs), "embed_tracks": sum(r["tracks"] for r in runs),
            "peak_gpu_alloc_mib": max(r["peak_gpu_alloc_mib"] for r in runs),
            "peak_gpu_reserved_mib": max(r["peak_gpu_reserved_mib"] for r in runs), "embed_chunks": len(runs)}


# =========================================================================== ours (repo env)


def cmd_embed_ours(a) -> None:
    import types

    import torch

    from live_caught import gpu_batch as G
    from live_caught.dataset import decode_audio_16k_mono
    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    from live_caught.models import load_encoder

    model_path = a.model or MODEL
    if a.model is None:
        assert sha256(MODEL) == MODEL_SHA, "release encoder sha256 mismatch"
    T = tracks()
    tag = a.out_tag or "ours"
    d = EMB / tag
    d.mkdir(parents=True, exist_ok=True)
    g = Guard(torch, a.max_gib, a.max_min)
    model = load_encoder(model_path, "cuda").eval()
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    done = 0
    t0 = time.perf_counter()
    for t in T:  # phase 1: 8 s / 2 s windows of every track, as the DB build and the stream path embed them
        f = d / f"{t['id']:03d}.npy"
        if f.exists():
            continue
        x = decode_audio_16k_mono(t["path"])
        cqt = fe.log_cqt(x, cmvn=False)
        with torch.no_grad():
            e, _ = G.encode_gpu(model, None, torch.from_numpy(cqt), hop_f=50, win_f=a.win_f, batch=a.bs)
        np.save(f, e.cpu().numpy().astype(np.float32))
        done += 1
        g(f"track {t['id']}")
    torch.cuda.synchronize()
    stats = merge_stats(d, {"wall_s": time.perf_counter() - t0, "tracks": done,
                            "peak_gpu_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20})
    embs = [np.load(d / f"{t['id']:03d}.npy") for t in T]
    print(f"embedded {done} tracks this run; windows {sum(map(len, embs))} (min {min(map(len, embs))} per track)")

    t1 = time.perf_counter()  # phase 2: score matrices
    W = window_rules(embs)
    scores = {r: both(m) for r, m in W.items()}

    def index(ids):
        e = np.ascontiguousarray(np.concatenate([embs[i] for i in ids]), dtype=np.float32)
        sid = np.concatenate([np.full(len(embs[i]), k) for k, i in enumerate(ids)])
        off = np.concatenate([np.arange(len(embs[i])) * 2.0 for i in ids])
        idx = types.SimpleNamespace(embeddings=e, song_ids=sid, arrangement_ids=np.zeros(len(e), np.int64), offsets_s=off,
                                    s1_scale=1.0, s1_offset=0.0)
        assert len(e) >= 2000, "ref_hubness samples 2000 rows"
        return G.Stage1Index(idx, G.ref_hubness(idx))

    def s1_scores(s1, ids, q):
        """{M: (len(ids),) Stage-1 track scores of query q; -inf = never in a step's top 6}."""
        rows = s1.rows(torch.from_numpy(embs[q]).cuda())
        out = {}
        for M in CTX.values():
            sid, _aid, _off, sc = s1.candidates(rows, M)
            sid, sc = sid.cpu().numpy().ravel(), sc.cpu().numpy().ravel()
            best = np.full(len(ids), -np.inf)
            ok = sid >= 0
            np.maximum.at(best, sid[ok], sc[ok])
            out[M] = best
        return out

    def key(best, mx):  # proposed references first (by Stage-1 score), then the rest by maxcos
        return np.where(np.isfinite(best), 10.0 + best, mx)

    with torch.no_grad():
        p160 = {M: np.full((160, 160), -np.inf) for M in CTX.values()}
        for q in range(160):
            ids = [i for i in range(160) if i != q]
            b = s1_scores(index(ids), ids, q)
            for M in CTX.values():
                p160[M][q, ids] = key(b[M], W["maxcos"][q, ids])
        p80 = {M: np.zeros((80, 80)) for M in CTX.values()}
        ids = list(range(80, 160))
        s1 = index(ids)
        for q in range(80):
            b = s1_scores(s1, ids, q)
            for M in CTX.values():
                p80[M][q] = key(b[M], W["maxcos"][q, 80:])
    for M in CTX.values():
        scores[f"s1_m{M}"] = {"p160": p160[M], "p80": p80[M]}
    stats.update(score_wall_s=time.perf_counter() - t1, score_peak_gpu_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                 encoder=Path(model_path).name, encoder_sha256=sha256(model_path), window_s=a.win_f / 25, hop_s=2.0, batch=a.bs,
                 windows=int(sum(map(len, embs))), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    save_scores(tag, scores, stats)


# =========================================================================== baselines (same-db-baselines env)


def clews_conf(conf: Path):
    """configuration.yaml as attribute dicts via yaml.safe_load (omegaconf is never imported); numeric strings become
    floats, as OmegaConf reads them.  Copied from benchmarks/same-db-baselines/run.py."""
    import yaml

    class A(dict):
        __getattr__ = dict.__getitem__

    def conv(x):
        if isinstance(x, dict):
            return A({k: conv(v) for k, v in x.items()})
        if isinstance(x, list):
            return [conv(v) for v in x]
        if isinstance(x, str):
            try:
                return float(x)
            except ValueError:
                return x
        return x

    return conv(yaml.safe_load(conf.read_text()))


def decode_clews(path: str, max_s: float):
    """CLEWS load_audio(n_channels=1, sample_rate=16000) with ffmpeg: float32 at 48 kHz, channel mean, CLEWS's own
    resample() (as in benchmarks/same-db-baselines/run.py decode), cut at test.py's maxlen."""
    import torch
    from utils.audio_utils import resample

    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", path, "-t", str(max_s), "-f", "f32le", "-ac", "2", "-ar", "48000", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = torch.from_numpy(np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()).mean(0, keepdim=True)
    return resample(x, 48000, SR)[0]


def cmd_embed(a) -> None:
    import importlib

    import torch

    sys.path.insert(0, str(REPO))
    from lib import tensor_ops as tops

    name, cfg = a.model, BASELINES[a.model]
    mdir = BASE / "models" / name
    T = tracks()
    d = EMB / name
    d.mkdir(parents=True, exist_ok=True)
    torch.backends.cudnn.benchmark = False  # test.py
    torch.set_float32_matmul_precision("medium")  # test.py
    g = Guard(torch, a.max_gib, a.max_min)
    conf = clews_conf(mdir / "configuration.yaml")
    model = importlib.import_module("models." + name).Model(conf.model, sr=int(conf.data.samplerate))
    model.load_state_dict(torch.load(mdir / "model_sd.pt", map_location="cpu", weights_only=True), strict=True)
    model = model.cuda().eval()
    L = int(cfg["L"] * SR)
    done = 0
    t0 = time.perf_counter()
    with torch.inference_mode():
        for t in T:  # Model.prepare's shingles (get_frames L s / 5 s hop, force_length), Model.embed, test.py precision 32
            f = d / f"{t['id']:03d}.npy"
            if f.exists():
                continue
            x = decode_clews(t["path"], MAXLEN)
            fr = tops.get_frames(x[None], L, int(QSHOP * SR), pad_mode=cfg["gfpad"])[0]
            fr = tops.force_length(fr, L, dim=-1, pad_mode=cfg["pad"], allow_longer=True)
            out = []
            for i in range(0, len(fr), a.bs):
                h = fr[i : i + a.bs].cuda()
                prep = model.cqt(h)[:, None] if name == "clews" else model.prepare(h, shingle_len=cfg["L"], shingle_hop=cfg["L"])
                z, _ = model.embed(prep)
                assert z.shape[1] == 1 and z.shape[2] == cfg["zdim"], z.shape
                out.append(z[:, 0].float().cpu())
            np.save(f, torch.cat(out).numpy())
            done += 1
            g(f"track {t['id']}")
    torch.cuda.synchronize()
    stats = merge_stats(d, {"wall_s": time.perf_counter() - t0, "tracks": done,
                            "peak_gpu_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
                            "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20})
    embs = [np.load(d / f"{t['id']:03d}.npy") for t in T]
    print(f"embedded {done} tracks this run; shingles {sum(map(len, embs))} (min {min(map(len, embs))} per track)")

    t1 = time.perf_counter()  # native: test.py / lib/eval.py, query and candidates in float16, default redux
    torch.manual_seed(0)  # CLEWS bpwr adds eps * rand to break ties
    S = max(map(len, embs))
    Z = torch.zeros(160, S, cfg["zdim"])
    for i, e in enumerate(embs):
        Z[i, : len(e)] = torch.from_numpy(e)
    Z = Z.half().float().cuda()
    Mk = Z.abs().max(-1)[0] < 1e-6
    D = torch.zeros(160, 160)
    with torch.inference_mode():
        for q in range(160):
            D[q] = model.distances(Z[q : q + 1], Z, qmask=Mk[q : q + 1], cmask=Mk).squeeze(0).float().cpu()
    scores = {r: both(m) for r, m in window_rules(embs).items()}
    scores["native"] = both(-D.numpy())
    stats.update(score_wall_s=time.perf_counter() - t1, score_peak_gpu_alloc_mib=torch.cuda.max_memory_allocated() / 2**20,
                 model_sd_sha256=sha256(mdir / "model_sd.pt"), shingle_s=cfg["L"], hop_s=QSHOP, maxlen_s=MAXLEN,
                 batch=a.bs, windows=int(sum(map(len, embs))), torch=torch.__version__, gpu=torch.cuda.get_device_name(0))
    save_scores(name, scores, stats)


# =========================================================================== rank (numpy, either env)


def ranks(S: np.ndarray, proto: str) -> list[int]:
    """Rank of the cover for each query; ties count against the cover."""
    out = []
    for q in range(len(S)):
        if proto == "p160":
            cand = np.array([j for j in range(160) if j != q])
            true = (q + 80) % 160
        else:
            cand, true = np.arange(80), q
        s = S[q, cand]
        st = S[q, true]
        out.append(int(1 + (s > st).sum() + ((s == st).sum() - 1)))
    return out


def cmd_rank(a) -> None:
    d = EMB / a.model
    z = np.load(d / "scores.npz")
    stats = json.loads((d / "stats.json").read_text())
    rules: dict[str, dict] = {}
    for k in z.files:
        r, p = k.split("__")
        rules.setdefault(r, {})[p] = ranks(z[k], p)
    T = tracks()
    label = LABELS.get(a.model, a.model)
    res = {"model": a.model, "label": label, "tracks": [Path(t["path"]).relative_to(AUDIO).as_posix() for t in T],
           "rank_note": "ranks[rule][protocol][i] = rank of query i's cover (p160: query = track i, list1 then list2; "
                        "p80: query = list1 track i against list2)", "ranks": rules, "stats": stats}
    RESULTS.mkdir(parents=True, exist_ok=True)
    (RESULTS / f"{a.model}.json").write_text(json.dumps(res, indent=1))
    print("wrote", RESULTS / f"{a.model}.json")
    table([res])


# =========================================================================== selfcheck (numpy only)


def cmd_selfcheck(a) -> None:
    """Encoder check: each track's first-half windows query the second halves of all 160 tracks (maxcos), with a gap
    of one window length so no audio is shared.  A working encoder finds its own track."""
    if a.model == "hashprint":  # no embeddings: hashprint.py covers80 ran its own check (noisy 6 s clip vs clean refs)
        print(f"{LABELS[a.model]}:", json.loads((EMB / a.model / "stats.json").read_text())["selfcheck"])
        return
    if a.model == "remove":  # remove.py stores per-track npz: 120 s windows at 5 s; first window vs windows from 120 s on
        r = remove_selfcheck()
        return
    win, hop = (8.0, 2.0) if a.model == "ours" else (BASELINES[a.model]["L"], QSHOP)
    gap = int(np.ceil(win / hop))
    E = [unit(np.load(EMB / a.model / f"{i:03d}.npy").astype(np.float32)) for i in range(160)]
    ok = [i for i, e in enumerate(E) if len(e) // 2 >= 1 and len(e) - len(e) // 2 - gap >= 1]
    A = [E[i][: len(E[i]) // 2] for i in ok]
    B = [E[i][len(E[i]) // 2 + gap :] for i in ok]
    cat, st = np.concatenate(B), np.cumsum([0] + [len(b) for b in B[:-1]])
    r = []
    for q in range(len(ok)):
        s = np.maximum.reduceat((A[q] @ cat.T).max(0), st)
        r.append(int(1 + (s > s[q]).sum()))
    r = np.asarray(r)
    print(f"{LABELS[a.model]}: half-vs-half self retrieval over {len(ok)} tracks ({win:g} s windows, {hop:g} s hop, "
          f"gap {gap} windows): P@1 {np.mean(r == 1):.3f} MR {r.mean():.2f}")


def remove_selfcheck() -> np.ndarray:
    """Re-MOVE: each track's first 120 s window queries the windows starting at >= 120 s (no shared audio) of every
    track long enough to have one (maxcos).  A working encoder finds its own track."""
    Z = [np.load(EMB / "remove" / f"{i:03d}.npz") for i in range(160)]
    sec = [z["starts"] / (44100 / 4096) for z in Z]  # remove.py stores starts in crema frames (44100/4096 fps)
    assert 4 < sec[0][1] < 6  # 5 s hop: fails if starts are ever read in the wrong unit
    ok = [i for i in range(160) if (sec[i] >= 120.0).any()]
    A = unit(np.stack([Z[i]["win"][0] for i in ok]).astype(np.float32))
    B = [unit(Z[i]["win"][sec[i] >= 120.0].astype(np.float32)) for i in ok]
    cat, st = np.concatenate(B), np.cumsum([0] + [len(b) for b in B[:-1]])
    r = []
    for q in range(len(ok)):
        s = np.maximum.reduceat(A[q] @ cat.T, st)
        r.append(int(1 + (s > s[q]).sum()))
    r = np.asarray(r)
    print(f"{LABELS['remove']}: first 120 s window vs windows from 120 s on, {len(ok)} tracks: P@1 {np.mean(r == 1):.3f} "
          f"MR {r.mean():.2f}")
    return r


# =========================================================================== score (numpy only)


def metrics(r: list[int]) -> tuple[float, float, float]:
    r = np.asarray(r, float)
    return float((1 / r).mean()), float(r.mean()), float((r == 1).mean())


def table(results: list[dict]) -> None:
    rule_order = ["native", "maxcos", "meanpool", "s1_m1", "s1_m5", "s1_m9"]
    print(f"{'model':<34} {'rule':<9} | {'p160 MAP':>8} {'MR1':>6} {'P@1':>6} | {'p80 MAP':>8} {'MR1':>6} {'P@1':>6} |"
          f" {'embed s':>7} {'peak MiB':>8}")
    for res in results:
        st = res["stats"]
        for r in [x for x in rule_order if x in res["ranks"]]:
            a = metrics(res["ranks"][r]["p160"])
            b = metrics(res["ranks"][r]["p80"])
            print(f"{res['label']:<34} {r:<9} | {a[0]:8.3f} {a[1]:6.2f} {a[2]:6.3f} | {b[0]:8.3f} {b[1]:6.2f} {b[2]:6.3f} |"
                  f" {st['embed_wall_s']:7.0f} {st.get('peak_gpu_alloc_mib', 0):8.0f}")  # 0 = cpu-only run


def cmd_score(_a) -> None:
    res = [json.loads((RESULTS / f"{m}.json").read_text()) for m in ["ours", "B3", *ORDER[1:]] if (RESULTS / f"{m}.json").exists()]
    for r in res:
        r["label"] = LABELS[r["model"]]
    missing = [m for m in ORDER if not (RESULTS / f"{m}.json").exists()]
    table(res)
    if missing:
        print("not run:", " ".join(missing))
    print("\npublished (each paper's own model and training data, not the checkpoints above):")
    for n, m, r1, p, src in PUBLISHED:
        print(f"  {n:<16} MAP {m:.3f} MR1 {r1:5.2f}  {p:<14} {src}")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch", help="download covers80.tgz (sha256-checked) and extract it")
    p = sub.add_parser("embed-ours", help="repo env: our 8 s windows + all our score matrices (resumable)")
    p.add_argument("--model", type=Path)
    p.add_argument("--out-tag")
    p.add_argument("--win-f", type=int, default=200, help="window length in 40 ms frames")
    p.add_argument("--bs", type=int, default=64)
    p.add_argument("--max-gib", type=float, default=6.0)
    p.add_argument("--max-min", type=float, default=9.5)
    p = sub.add_parser("embed", help="baseline env: one baseline's native shingles + score matrices (resumable)")
    p.add_argument("--model", required=True, choices=list(BASELINES))
    p.add_argument("--bs", type=int, default=None)
    p.add_argument("--max-gib", type=float, default=6.0)
    p.add_argument("--max-min", type=float, default=9.5)
    p = sub.add_parser("rank", help="score matrices -> per-query ranks in results/<model>.json")
    p.add_argument("--model", required=True)
    p = sub.add_parser("selfcheck", help="encoder check: first half of each track vs the second halves (needs emb/)")
    p.add_argument("--model", required=True, choices=ORDER)
    sub.add_parser("score", help="print the table from results/ alone")
    a = ap.parse_args()
    if a.cmd == "embed" and a.bs is None:
        a.bs = BASELINES[a.model]["bs"]
    {"fetch": cmd_fetch, "embed-ours": cmd_embed_ours, "embed": cmd_embed, "rank": cmd_rank, "selfcheck": cmd_selfcheck, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
