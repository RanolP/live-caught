"""Same-DB baselines: five public version-matching models (CLEWS, CQTNet, DVINet+, CoverHunterC, ByteCover2x; Sony's
Zenodo bundle 15045900) against live-caught v0.7.2 under one reference DB (the 1376 arrangements of
live_caught_music_db_v0.6.0) and one eval (scripts/score_site_eval.py rows on the three recordings of
configs/lsreval.json).  Method, results and caveats: benchmarks/same-db-baselines/README.md.

Two environments.  The models run in the uv project of this directory (pyproject.toml + uv.lock, torch 2.3.1+cu121) for
`convert`, `embed` and `measure`; the repo env (root pyproject) runs `fetch`, `refs`, `native`, `pipeline`, `freeze` and
`score`.  They exchange plain .npy/.json caches under the artifacts directory (gitignored; --artifacts or
$LC_BENCH_ARTIFACTS, default artifacts/benchmarks/same-db-baselines).  Small outputs land in results/ (committed).

  C="uv run --project benchmarks/same-db-baselines python -I"
  uv run python benchmarks/same-db-baselines/run.py score                 # needs only results/ (no GPU, no caches)
  # full rerun, per --model M in {clews,cqtnet,dvinetp,coverhunterc,bytecover2x}:
  uv run python benchmarks/same-db-baselines/run.py fetch --model M       # clews repo at its pinned commit + checkpoint, sha256-checked
  uv run python benchmarks/same-db-baselines/run.py refs                  # DB arrangement -> opus file, by exact content hash
  $C benchmarks/same-db-baselines/run.py --model M convert                # checkpoint -> weights-only state dict (restricted unpickler)
  $C benchmarks/same-db-baselines/run.py --model M embed                  # embeddings of refs, DB rows and VODs
  uv run python benchmarks/same-db-baselines/run.py --model M native      # variants (a)/(b)/(c): the model alone over VOD windows
  uv run python benchmarks/same-db-baselines/run.py --model M pipeline    # the model's embeddings inside the v0.7.2 pipeline
  uv run python benchmarks/same-db-baselines/run.py freeze                # sizes.json, embed_stats.json, inputs.json into results/

Thresholds of every variant are picked on the dev recordings A1 and A2 by "Time labelled correctly", the way v0.7.2's
were.  The third recording, y6AVt4Q3aCg, is a test recording and is only scored.
"""
from __future__ import annotations

import argparse
import hashlib
import io
import json
import os
import shutil
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).resolve().parent
RESULTS = HERE / "results"  # committed: per-VOD predicted ranges, thresholds, cost, sizes (read by `score`)
ART = Path(os.environ.get("LC_BENCH_ARTIFACTS", ROOT / "artifacts/benchmarks/same-db-baselines"))  # gitignored: checkpoints, caches
REPO = ART / "clews-repo"  # sony/clews at the commit pinned in models.json (`fetch`)
SHARED = ART / "shared"  # model-independent caches: refs.json, db_row_*.npy, our own embeddings, and CLEWS's own arrays
CKPT = CONF = SD = CACHE = OUT = None  # set by select_model
REL = ROOT / "artifacts/release"
DB = REL / "live_caught_music_db_v0.6.0.lcvdb.npz"
DB_SHA = "d21442f504b82c45136daccc647405f3c0e29e3081975cbffb4af4b246d616e6"
WORKS = REL / "catalog_works_v0.6.0.jsonl"
WORKS_SHA = "1b57e247c00bb8f236e586853e2b8f94805724a4faf6eb1373036acae4b2a334"
MODEL = REL / "cqt_resnet_p_db_only_8s_v0.6.0.pt"
HEAD = REL / "singing_head_v0.6.0.pt"
VODS = {"3TCowdo4WN4": "A1", "8Xlc9NOKjMY": "A2", "y6AVt4Q3aCg": "test"}  # recordings of configs/lsreval.json
DEV = ("3TCowdo4WN4", "8Xlc9NOKjMY")  # thresholds are picked on these two only
LABELS = ROOT / "eval/live_sing_range"  # hand labels of a recording that has no site timeline
AUDIO = ROOT / "data/demo_vods"
SITE = ROOT / "web/public/timelines"  # hand labels, titles and durations of A1 and A2
RELEASES = ROOT / "eval/releases"  # what each release of ours printed; v0.7.2 shares v0.7.0's weights and DB
OURS = "v0.7.0"
NEWEST = "v0.8.0-pre.2"
SR = 16000
WIN = 20.0  # model shingle (s): CLEWS 20, coverhunterc 20, cqtnet / dvinetp / bytecover2x 150 (their configuration.yaml)
HOP = 5.0  # shingle hop for the native variant (inference.py default 5; 30 for the 150 s models, see MODELS)
CENTER = 6.0  # a WIN s window centred on our 8 s window [t, t+8) starts at t - (WIN-8)/2
FAST = 5.0  # our fast-lock context (s)
ZDIM = 1024
MODNAME = "clews"
PAD = "repeat"  # the model's own force_length pad mode (prepare)
GFPAD = "repeat"  # the model's own get_frames pad mode (prepare)
DIST = "nsqeuc"  # the model's own distance (models/<m>.py distances)
NAT_SETS = ((120.0, 30.0), (20.0, 5.0))  # native variant (window s, hop s); the first one is "native (b)"
_MANIFEST = json.loads((HERE / "models.json").read_text())
# Per model: its configuration.yaml shingling.len, pad modes and distance as written in repo/models/<m>.py (models.json).
# hop is the shingle hop of our native variant (configuration says hop = len; inference.py defaults to 5 s, which for a
# 150 s shingle is 30x redundant on the references -> 30 s here).
MODELS = {n: {**m, "nat": tuple(tuple(x) for x in m["nat"])} for n, m in _MANIFEST["models"].items()}
# Models outside the CLEWS checkpoint family: their own scripts write (W, arrangements) distances of every native window
# to ART/models/<name>/cache/nat_<vid>_<win>_<hop>.npz; only the native columns exist for them (no in-pipeline).
EXTERNAL = {
    "remove": {"label": "Re-MOVE", "L": 120.0, "hop": 30.0, "zdim": 256, "pad": None, "gfpad": None, "dist": "cos",
               "nat": ((120.0, 30.0), (180.0, 30.0)), "script": "benchmarks/remove/remove.py lsre",
               "desc": "whole-reference crema-PCP embedding vs the window's embedding, 1 - cosine (setlist_id)"},
    "hashprint": {"label": "hashprint", "L": 6.0, "hop": 3.0, "zdim": 64, "pad": None, "gfpad": None,
                  "dist": "1-agreement", "nat": ((6.0, 3.0), (20.0, 5.0)), "script": "benchmarks/hashprint/hashprint.py lsre",
                  "desc": "1 - max bit agreement over reference offsets and 9 pitch shifts (B=3 search, top 20 rescored at B=1)"},
}
ALL = {**MODELS, **EXTERNAL}


def select_model(name: str) -> None:
    """Point the module-level paths and geometry at one model of MODELS (default clews = the original behaviour)."""
    global CKPT, CONF, SD, CACHE, OUT, WIN, HOP, CENTER, ZDIM, MODNAME, PAD, GFPAD, DIST, NAT_SETS
    m = ALL[name]
    d = ART / "models" / name
    CKPT, CONF, SD = d / "checkpoint_best.ckpt", d / "configuration.yaml", d / "model_sd.pt"
    CACHE = SHARED if name == "clews" else d / "cache"  # CLEWS's arrays live beside the shared ones
    OUT = RESULTS / name
    WIN, HOP, ZDIM, MODNAME = m["L"], m["hop"], m["zdim"], name
    CENTER = (WIN - 8.0) / 2
    PAD, GFPAD, DIST, NAT_SETS = m["pad"], m["gfpad"], m["dist"], m["nat"]


def sha256(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for b in iter(lambda: f.read(1 << 22), b""):
            h.update(b)
    return h.hexdigest()


# =========================================================================== refs (repo env)


def cmd_refs(_a) -> None:
    """Map every DB arrangement to the opus file it was embedded from: its int8 rows + offsets must equal the
    quantized data/emb/<model_id>/<key>.npz of exactly one source.  Any unmatched or ambiguous arrangement stops."""
    sys.path.insert(0, str(ROOT / "src"))
    from collections import defaultdict

    from live_caught import dbbuild as B
    from live_caught.vectordb import quantize_unit_int8

    assert sha256(DB) == DB_SHA, "release DB sha256 mismatch"
    d = np.load(DB, allow_pickle=True)
    mid = str(d["model_id"])
    sids = [str(s) for s in d["song_ids"]]
    aids, offs, rs, q = d["row_aids"], d["row_offs"], d["row_sids"], d["q_embs"]
    h2k = defaultdict(list)
    for p in sorted((ROOT / "data/emb" / mid).glob("*.npz")):
        v, o = B.load_emb(p, mid)
        qq = quantize_unit_int8(np.asarray(v, np.float32))
        h2k[hashlib.sha1(qq.tobytes() + np.asarray(o, np.float32).tobytes()).hexdigest()].append(p.stem)
    out, bad = [], []
    n_arr = int(aids.max()) + 1
    for a in range(n_arr):
        m = aids == a
        h = hashlib.sha1(np.ascontiguousarray(q[m]).tobytes() + offs[m].astype(np.float32).tobytes()).hexdigest()
        ks = h2k.get(h, [])
        sidx = set(rs[m].tolist())
        op = ROOT / "data/opus" / f"{ks[0]}.opus" if len(ks) == 1 else None
        if len(ks) != 1 or len(sidx) != 1 or not op.exists():
            bad.append((a, ks, len(sidx)))
            continue
        out.append(dict(arr_id=a, song_id=sids[sidx.pop()], key=ks[0], opus=str(op), n_rows=int(m.sum()),
                        off_min=float(offs[m].min()), off_max=float(offs[m].max())))
    print(f"arrangements {n_arr} matched {len(out)} bad {len(bad)} rows {sum(r['n_rows'] for r in out)}/{len(aids)} "
          f"songs {len({r['song_id'] for r in out})}/{len(sids)}")
    if bad or sum(r["n_rows"] for r in out) != len(aids):
        raise SystemExit(f"GATE FAIL: {bad[:10]}")
    SHARED.mkdir(parents=True, exist_ok=True)
    (SHARED / "refs.json").write_text(json.dumps(out))
    np.save(SHARED / "db_row_aids.npy", aids.astype(np.int32))
    np.save(SHARED / "db_row_offs.npy", offs.astype(np.float32))
    print("gate PASS; wrote", SHARED / "refs.json")


# =========================================================================== CLEWS env helpers


def clews_conf():
    """configuration.yaml as nested attribute dicts, read with yaml.safe_load (omegaconf is never imported).  YAML 1.1
    reads "1e-6" as a string; numeric strings become floats, as OmegaConf would read them."""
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

    return conv(yaml.safe_load(CONF.read_text()))


def clews_model(device: str = "cuda"):
    import torch

    conf = clews_conf()
    model = model_class()(conf.model, sr=int(conf.data.samplerate))
    model.load_state_dict(torch.load(SD, map_location="cpu", weights_only=True), strict=True)
    return model.to(device).eval()


def model_class():
    import importlib

    sys.path.insert(0, str(REPO))
    return importlib.import_module("models." + MODNAME).Model


def cmd_convert(_a) -> None:
    """Checkpoint -> weights-only state dict.  The checkpoint pickles an omegaconf config next to the weights, so
    weights_only=True refuses it.  A restricted Unpickler resolves only the 9 references the archive's GLOBAL opcodes
    name (pickletools): the 6 builtins/collections/torch ones for real, the 5 omegaconf classes and typing.Any to one
    inert stub; anything else raises.  torch's own persistent_load still reads the storages."""
    import collections
    import pickle
    import types

    import torch
    import torch._utils

    assert "omegaconf" not in sys.modules
    print("checkpoint sha256", sha256(CKPT), CKPT.stat().st_size, "bytes", flush=True)

    class Stub:
        def __init__(self, *a, **k):
            self.args = (a, k)

        def __setstate__(self, state):
            self.state = state

    real = {("__builtin__", "dict"): dict, ("__builtin__", "list"): list, ("__builtin__", "long"): int,
            ("collections", "OrderedDict"): collections.OrderedDict, ("collections", "defaultdict"): collections.defaultdict,
            ("torch._utils", "_rebuild_tensor_v2"): torch._utils._rebuild_tensor_v2}
    # torch's UnpicklerWrapper resolves names containing "Storage" (torch FloatStorage, LongStorage) to its StorageType
    # dtype tags before delegating here; they are counted from its own lookups below.
    stub = {("omegaconf.base", "ContainerMetadata"), ("omegaconf.base", "Metadata"), ("omegaconf.dictconfig", "DictConfig"),
            ("omegaconf.listconfig", "ListConfig"), ("omegaconf.nodes", "AnyNode"), ("typing", "Any")}
    calls: collections.Counter = collections.Counter()

    class Restricted(pickle.Unpickler):
        def find_class(self, module, name):
            calls[(module, name)] += 1
            if (module, name) in real:
                return real[(module, name)]
            if (module, name) in stub:
                return Stub
            raise pickle.UnpicklingError(f"refused global {module}.{name}")

    mod = types.ModuleType("restricted_pickle")
    mod.Unpickler = Restricted
    mod.__name__ = "restricted_pickle"
    st_calls: collections.Counter = collections.Counter()
    orig = torch.serialization.StorageType

    class CountingStorageType(orig):
        def __init__(self, name):
            st_calls[("torch", name)] += 1
            super().__init__(name)

    torch.serialization.StorageType = CountingStorageType
    try:
        state = torch.load(CKPT, map_location="cpu", weights_only=False, pickle_module=mod)
    finally:
        torch.serialization.StorageType = orig
    print("find_class calls:", {f"{m}.{n}": c for (m, n), c in sorted(calls.items())})
    print("storage lookups (torch wrapper):", {f"{m}.{n}": c for (m, n), c in sorted(st_calls.items())})
    assert "omegaconf" not in sys.modules, "omegaconf got imported"
    print("top-level keys:", list(state.keys()))
    print("conf model section in checkpoint is the stub:", type(state.get("conf")).__name__)
    sd = state["model"]
    assert all(isinstance(v, torch.Tensor) for v in sd.values())
    sd = collections.OrderedDict((k, v.clone()) for k, v in sd.items())
    Model = model_class()
    conf = clews_conf()
    m = Model(conf.model, sr=int(conf.data.samplerate))
    r = m.load_state_dict(sd, strict=True)
    print("strict load:", r)
    torch.save(sd, SD)
    sd2 = torch.load(SD, map_location="cpu", weights_only=True)
    m2 = Model(conf.model, sr=int(conf.data.samplerate))
    print("round trip strict load:", m2.load_state_dict(sd2, strict=True))
    assert sd2.keys() == sd.keys() and all(torch.equal(sd[k], sd2[k]) for k in sd)
    print(f"wrote {SD} ({SD.stat().st_size / 1e6:.1f} MB, {len(sd)} tensors, "
          f"{sum(v.numel() for k, v in sd.items() if not k.endswith(('running_mean', 'running_var', 'num_batches_tracked')))} params+cqt kernels)")
    assert "omegaconf" not in sys.modules


def decode(path: Path, max_s: float | None = None):
    """CLEWS load_audio(n_channels=1, sample_rate=16000) with ffmpeg in place of torchaudio's backend: float32 at
    48 kHz, channel mean, then CLEWS's own resample() (soxr, x0.5 / x2, clip guard)."""
    import subprocess

    import torch

    sys.path.insert(0, str(REPO))
    from utils.audio_utils import resample

    cmd = ["ffmpeg", "-v", "error", "-nostdin", "-i", str(path)]
    if max_s:
        cmd += ["-t", str(max_s)]
    cmd += ["-f", "f32le", "-ac", "2", "-ar", "48000", "-"]
    raw = subprocess.run(cmd, check=True, capture_output=True).stdout
    x = torch.from_numpy(np.frombuffer(raw, np.float32).reshape(-1, 2).T.copy()).mean(0, keepdim=True)
    return resample(x, 48000, SR)[0]  # (T,)


def model_prep(m, h):
    """(B, WIN*SR) audio -> the model's embed() input (B, 1, C, T).  CLEWS: its CQT, as before; the others: their own
    prepare() on a window that is exactly one shingle (get_frames gives one frame; force_length is a no-op)."""
    if MODNAME == "clews":
        return m.cqt(h)[:, None]
    return m.prepare(h, shingle_len=WIN, shingle_hop=WIN)


def model_embed(m, h):
    z, _ = m.embed(model_prep(m, h))
    assert z.shape[1] == 1 and z.shape[2] == ZDIM, (z.shape, ZDIM, tuple(h.shape))
    return z[:, 0]


class Embedder:
    """WIN s windows -> embeddings, exactly Model.prepare (CQT) + Model.embed per window; windows shorter than WIN are
    padded as the model's own force_length does (PAD)."""

    def __init__(self, model, device="cuda", bs=64):
        import torch

        sys.path.insert(0, str(REPO))
        from lib import tensor_ops as tops

        self.m, self.dev, self.bs, self.tops, self.torch = model, device, bs, tops, torch
        self.L = int(WIN * SR)
        self.n = 0

    def frames(self, x, starts_s, length_s=WIN):
        """(N, L) windows of x at starts (s), each length_s long, repeat-padded to 20 s."""
        torch = self.torch
        ln = int(round(length_s * SR))
        out = []
        for s in starts_s:
            a = int(round(s * SR))
            seg = x[a : a + ln]
            assert len(seg) > 0, f"empty window at {s} s of {len(x) / SR:.1f} s"
            if len(seg) < self.L:
                seg = self.tops.force_length(seg[None], self.L, dim=-1, pad_mode=PAD)[0]  # cut back to exactly L after padding
            out.append(seg)
        return torch.stack(out)

    def native(self, x):
        """Model.prepare's shingles of a whole track: get_frames(20 s, 5 s, pad_end, repeat)."""
        f = self.tops.get_frames(x[None], self.L, int(HOP * SR), pad_mode=GFPAD)[0]
        return self.tops.force_length(f, self.L, dim=-1, pad_mode=PAD, allow_longer=True)

    def run_starts(self, x, starts_s, length_s=None):
        """Embeddings of the windows at `starts_s`, built and embedded one batch at a time (150 s windows of a whole VOD
        would not fit in RAM stacked)."""
        length_s = WIN if length_s is None else length_s
        out = [self(self.frames(x, starts_s[i : i + self.bs], length_s)) for i in range(0, len(starts_s), self.bs)]
        return np.concatenate(out) if out else np.zeros((0, ZDIM), np.float32)

    def __call__(self, frames):
        torch = self.torch
        out = []
        with torch.inference_mode():
            for i in range(0, len(frames), self.bs):
                h = frames[i : i + self.bs].to(self.dev, non_blocking=True)
                out.append(model_embed(self.m, h).float().cpu())
        self.n += len(frames)
        return torch.cat(out).numpy() if out else np.zeros((0, ZDIM), np.float32)


def vod_windows(dur_s: float):
    """Variant-2 window starts on our 2 s step grid: `grid` = WIN s centred on [2k, 2k+8); `fast` = [2k, 2k+5) padded.
    Steps past the audio end (the pipeline uses only the first n) are clamped to the last full window."""
    k = np.arange(int(dur_s // 2) + 1)
    c = np.clip(2.0 * k - CENTER, 0, max(0.0, dur_s - WIN))
    return c, np.minimum(2.0 * k, max(0.0, dur_s - FAST))


def clews_setup():
    import torch

    torch.backends.cudnn.benchmark = True
    torch.set_float32_matmul_precision("medium")  # inference.py's setting (TF32)
    return torch


def cmd_embed(a) -> None:
    """All CLEWS embeddings, written per phase and per block of 100 references (part files, resumable), so a crash
    keeps finished work.  --refs N / --vod-s S limit the input for the small-input measurement.  Aborts when the
    peak torch allocation passes --max-gib or the wall time passes --max-min."""
    from concurrent.futures import ThreadPoolExecutor

    torch = clews_setup()
    refs = json.loads((SHARED / "refs.json").read_text())
    row_aids, row_offs = np.load(SHARED / "db_row_aids.npy"), np.load(SHARED / "db_row_offs.npy")
    if a.refs:
        refs = refs[: a.refs]
    model = clews_model()
    emb = Embedder(model, bs=a.bs)
    out = Path(a.out or CACHE)
    parts = out / "parts"
    parts.mkdir(parents=True, exist_ok=True)
    T = {"decode_wait": 0.0, "embed_ref": 0.0, "embed_rows": 0.0, "embed_vod": 0.0}
    torch.cuda.reset_peak_memory_stats()
    t0 = time.perf_counter()

    def guard(where):
        pk = torch.cuda.max_memory_allocated() / 2**30
        el = (time.perf_counter() - t0) / 60
        if pk > a.max_gib or el > a.max_min:
            raise SystemExit(f"STOP at {where}: peak alloc {pk:.2f} GiB (limit {a.max_gib}), wall {el:.1f} min "
                             f"(limit {a.max_min})")

    for vid in VODS:  # phase 1: VODs
        if a.vod and vid != a.vod:
            continue
        if (out / f"vod_{vid}_fast.npy").exists() and not a.vod_s:
            print(f"{vid}: cached", flush=True)
            continue
        x = decode(AUDIO / f"{vid}.opus", a.vod_s)
        dur = len(x) / SR
        t = time.perf_counter()
        nat = emb(emb.native(x))
        g = vod_windows(dur)
        grid, fast = emb.run_starts(x, g[0]), emb.run_starts(x, g[1], FAST)
        torch.cuda.synchronize()
        T["embed_vod"] += time.perf_counter() - t
        np.save(out / f"vod_{vid}_native.npy", nat)
        np.save(out / f"vod_{vid}_grid.npy", grid)
        np.save(out / f"vod_{vid}_fast.npy", fast)
        print(f"{vid} {dur:.0f}s native {nat.shape} grid {grid.shape} fast {fast.shape} "
              f"{time.perf_counter() - t0:.0f}s peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        guard(vid)
    if a.vod_only:
        refs = []

    ex = ThreadPoolExecutor(a.workers)  # phase 2: references, native shingles + DB-row windows, in blocks
    BLK = 100
    blocks = [refs[i : i + BLK] for i in range(0, len(refs), BLK)]
    todo = [(bi, blk) for bi, blk in enumerate(blocks) if not (parts / f"refs_{bi:03d}.npz").exists()]
    futs = {}

    def submit(k):
        if k < len(todo):
            futs[k] = [ex.submit(decode, Path(r["opus"])) for r in todo[k][1]]

    submit(0)
    for k, (bi, blk) in enumerate(todo):
        submit(k + 1)  # prefetch the next block while this one embeds
        nat_e, nat_a, nat_s, row_i, row_z = [], [], [], [], []
        for r, fu in zip(blk, futs.pop(k)):
            t = time.perf_counter()
            x = fu.result()
            T["decode_wait"] += time.perf_counter() - t
            dur = len(x) / SR
            t = time.perf_counter()
            e = emb(emb.native(x))
            torch.cuda.synchronize()
            T["embed_ref"] += time.perf_counter() - t
            nat_e.append(e.astype(np.float16))
            nat_a.append(np.full(len(e), r["arr_id"], np.int32))
            nat_s.append(np.arange(len(e), dtype=np.float32) * HOP)
            idx = np.nonzero(row_aids == r["arr_id"])[0]
            assert len(idx) == r["n_rows"]
            st = np.clip(row_offs[idx] - CENTER, 0, max(0.0, dur - WIN))
            t = time.perf_counter()
            z = emb.run_starts(x, st)
            torch.cuda.synchronize()
            T["embed_rows"] += time.perf_counter() - t
            row_i.append(idx.astype(np.int64))
            row_z.append(z.astype(np.float16))
        np.savez(parts / f"refs_{bi:03d}.npz", nat_e=np.concatenate(nat_e), nat_a=np.concatenate(nat_a),
                 nat_s=np.concatenate(nat_s), row_i=np.concatenate(row_i), row_z=np.concatenate(row_z))
        print(f"block {bi + 1}/{len(blocks)} {time.perf_counter() - t0:.0f}s windows {emb.n} "
              f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
        guard(f"block {bi}")
    ex.shutdown()

    if refs:  # assemble
        P = [np.load(parts / f"refs_{bi:03d}.npz") for bi in range(len(blocks))]
        np.save(out / "ref_native.npy", np.concatenate([p["nat_e"] for p in P]))
        np.save(out / "ref_native_arr.npy", np.concatenate([p["nat_a"] for p in P]))
        np.save(out / "ref_native_start.npy", np.concatenate([p["nat_s"] for p in P]))
        ri = np.concatenate([p["row_i"] for p in P])
        if not a.refs:
            assert len(ri) == len(row_aids) and len(np.unique(ri)) == len(row_aids), "DB rows not all embedded once"
            rows = np.zeros((len(row_aids), ZDIM), np.float16)
            rows[ri] = np.concatenate([p["row_z"] for p in P])
            np.save(out / "db_rows.npy", rows)
    wall = time.perf_counter() - t0
    stats = {"wall_s": wall, "windows": emb.n, "refs": len(refs), "blocks_run": len(todo),
             "peak_gpu_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
             "peak_gpu_reserved_mib": torch.cuda.max_memory_reserved() / 2**20, **T}
    print(json.dumps(stats))
    (out / "embed_stats.json").write_text(json.dumps(stats))


def cmd_measure(a) -> None:
    """Params; GPU ms per 20 s window (batch a.bs, and batch 1); 1-thread CPU ms per window (batch 1).  CQT included
    (it is inside the CLEWS model).  Runs alternate GPU/CPU for a.runs rounds."""
    torch = clews_setup()
    torch.manual_seed(0)
    mg = clews_model("cuda")
    train_only = ("cqt.", "fc1.", "ce_layer.", "center_loss.", "triplet_loss.", "ce_loss.")  # CQT kernels / loss heads
    n_par = sum(p.numel() for n, p in mg.named_parameters() if not n.startswith(train_only))
    n_all = sum(p.numel() for n, p in mg.named_parameters() if not n.startswith("cqt."))
    n_cqt = sum(b.numel() for n, b in mg.named_buffers() if n.startswith("cqt.")) + \
        sum(p.numel() for n, p in mg.named_parameters() if n.startswith("cqt."))
    torch.set_num_threads(1)
    mc = clews_model("cpu")
    x = torch.randn(a.bs, int(WIN * SR)) * 0.1
    cqt_f = (lambda m, xx: m.cqt(xx)) if MODNAME == "clews" else (lambda m, xx: model_prep(m, xx))
    res = {"gpu_b%d" % a.bs: [], "gpu_b1": [], "cpu1_b1": [], "cpu1_b1_cqt_only": [], "cpu1_b1_embed_only": []}

    def run(m, xx, dev, reps):
        with torch.inference_mode():
            xx = xx.to(dev)
            z = model_embed(m, xx)  # warm
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(reps):
                z = model_embed(m, xx)
            if dev == "cuda":
                torch.cuda.synchronize()
            assert torch.isfinite(z).all() and z.shape == (len(xx), ZDIM)
            return (time.perf_counter() - t) / reps / len(xx) * 1000

    def run_part(m, xx, reps, part):
        with torch.inference_mode():
            h = model_prep(m, xx)
            f = (lambda: model_prep(m, xx)) if part == "cqt" else (lambda: m.embed(h))
            f()
            t = time.perf_counter()
            for _ in range(reps):
                y = f()
            y = y[0] if isinstance(y, tuple) else y
            assert torch.isfinite(y).all()
            return (time.perf_counter() - t) / reps / len(xx) * 1000

    for _ in range(a.runs):
        res["gpu_b%d" % a.bs].append(run(mg, x, "cuda", 5))
        res["cpu1_b1"].append(run(mc, x[:1], "cpu", 2))
        res["gpu_b1"].append(run(mg, x[:1], "cuda", 20))
        res["cpu1_b1_cqt_only"].append(run_part(mc, x[:1], 5, "cqt"))
        res["cpu1_b1_embed_only"].append(run_part(mc, x[:1], 2, "embed"))
    out = {"params_excl_cqt": n_par, "params_incl_loss_heads": n_all, "win_s": WIN, "cqt_kernel_elems": n_cqt, "emb_dim": ZDIM, "threads": torch.get_num_threads()}
    for k, v in res.items():
        out[k] = {"median_ms": float(np.median(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)}
    print(json.dumps(out, indent=1))
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / ("cost_clews.json" if MODNAME == "clews" else "cost.json")).write_text(json.dumps(out, indent=1))


def cmd_measure_ours(a) -> None:
    """Our encoder of release a.release (+ singing head) in torch, the same way cmd_measure times CLEWS: GPU ms per 8 s window at
    batch a.bs (bf16 autocast, as encode_gpu runs it) and batch 1; 1-thread CPU fp32 ms per window at batch 1, encoder
    alone and the log-CQT frontend for 8 s of audio alone.  The release figure (9.19 ms) is ONNX QUInt8, not torch."""
    import torch

    repo_setup()
    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    from live_caught.models import load_encoder
    from live_caught.singing import SingingHead

    torch.manual_seed(0)
    weights = REL / f"cqt_resnet_p_db_only_8s_{a.release}.pt"

    def mk(dev):
        return load_encoder(weights, dev).eval()

    mg, hg = mk("cuda"), SingingHead(REL / f"singing_head_{a.release}.pt").net.cuda().eval()
    n_par = sum(p.numel() for p in mg.parameters())
    n_head = sum(p.numel() for p in hg.parameters())
    torch.set_num_threads(1)
    mc = mk("cpu")
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    aud = (np.random.default_rng(0).standard_normal(8 * SR) * 0.1).astype(np.float32)
    nb = fe.log_cqt(aud, cmvn=False).shape[0]
    x = torch.randn(a.bs, 1, nb, 200)
    cap = []
    mg.head.register_forward_pre_hook(lambda _m, inp: cap.append(inp[0]))

    def run(xx, dev, reps):
        m = mg if dev == "cuda" else mc
        with torch.inference_mode():
            xx = xx.to(dev)

            def f():
                if dev == "cuda":
                    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                        z = m(xx)
                    return z, hg(cap.pop().float())
                return m(xx), None

            f()
            if dev == "cuda":
                torch.cuda.synchronize()
            t = time.perf_counter()
            for _ in range(reps):
                z, _ = f()
            if dev == "cuda":
                torch.cuda.synchronize()
            assert torch.isfinite(z).all() and z.shape == (len(xx), 128)
            return (time.perf_counter() - t) / reps / len(xx) * 1000

    def front(reps):
        fe.log_cqt(aud, cmvn=False)
        t = time.perf_counter()
        for _ in range(reps):
            fe.log_cqt(aud, cmvn=False)
        return (time.perf_counter() - t) / reps * 1000

    res = {"gpu_b%d" % a.bs: [], "gpu_b1": [], "cpu1_b1": [], "cpu1_frontend_8s": []}
    for _ in range(a.runs):
        res["gpu_b%d" % a.bs].append(run(x, "cuda", 20))
        res["cpu1_b1"].append(run(x[:1], "cpu", 20))
        res["gpu_b1"].append(run(x[:1], "cuda", 50))
        res["cpu1_frontend_8s"].append(front(20))
    out = {"params": n_par, "head_params": n_head, "emb_dim": 128, "threads": torch.get_num_threads()}
    if a.release == "v0.6.0":
        out["release_onnx_quint8_cpu1_ms"] = 9.19
    for k, v in res.items():
        out[k] = {"median_ms": float(np.median(v)), "min": float(min(v)), "max": float(max(v)), "n": len(v)}
    print(json.dumps(out, indent=1))
    (RESULTS / "ours").mkdir(parents=True, exist_ok=True)
    (RESULTS / "ours" / ("cost_ours.json" if a.release == "v0.6.0" else f"cost_ours_{a.release}.json")).write_text(json.dumps(out, indent=1))


# =========================================================================== repo env: shared


def repo_setup():
    sys.path.insert(0, str(ROOT / "src"))
    from live_caught import range_eval as R

    return R


def site(vid):
    """Title, duration and hand ranges of a recording."""
    if (SITE / f"{vid}.json").exists():
        return json.loads((SITE / f"{vid}.json").read_text(encoding="utf-8"))
    d = json.loads((LABELS / f"{vid}.json").read_text(encoding="utf-8"))
    return {"title": d.get("title", vid), "duration_s": d["duration_s"],
            "hand": [{"start_s": x["start"], "end_s": x["end"], "label": x["label"]} for x in d["ranges"]]}


def arr_canonical():
    """arrangement id -> canonical song id, as the pipeline names songs (ShingleIndex.idx_to_canonical_id)."""
    repo_setup()
    from live_caught.catalog import SongCatalog
    from live_caught.vectordb import ExternalVectorDB

    assert sha256(DB) == DB_SHA and sha256(WORKS) == WORKS_SHA
    cat = SongCatalog.load(WORKS)
    db0 = ExternalVectorDB.load(DB)
    idx = db0.to_shingle_index(cat)
    m = {}
    for s, ar in zip(idx.song_ids.tolist(), idx.arrangement_ids.tolist()):
        m[ar] = idx.idx_to_canonical_id[s]
    return m, cat, db0, idx


def cells_from_ranges(R, rs, n):
    return R._grid_labels(rs, n)


def ranges_from_cells(R, lab, grid=0.1):
    out, s = [], 0
    for i in range(1, len(lab) + 1):
        if i == len(lab) or lab[i] != lab[s]:
            out.append(R.Range(round(s * grid, 1), round(i * grid, 1), str(lab[s])))
            s = i
    return out


def our_p(vid):
    """Our v0.6.0 model + head on the VOD, as build_demo_timelines_fast.py runs it for the site: per-step singing p,
    step embeddings (8 s) and fast-lock embeddings (5 s), cached."""
    f = SHARED / f"ours_{vid}.npz"
    if f.exists():
        z = np.load(f)
        if "emb5" in z:
            return z["p"], z["emb"], z["emb5"]
    import torch

    repo_setup()
    from live_caught import gpu_batch as GB
    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    from live_caught.models import CQTResNetPrecision
    from live_caught.pcm_cache import load_pcm_16k
    from live_caught.singing import SingingHead

    sd = torch.load(MODEL, map_location="cuda", weights_only=True)
    model = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).cuda().eval()
    model.load_state_dict(sd)
    head = SingingHead(HEAD).net.cuda()
    aud, _ = load_pcm_16k(AUDIO / f"{vid}.opus", None)
    cqt_cpu = torch.from_numpy(LogFreqFrontend(LogFreqConfig(bins_per_octave=24)).log_cqt(aud, cmvn=False))
    emb, p = GB.encode_gpu(model, head, cqt_cpu)
    emb5, _ = GB.encode_gpu(model, None, cqt_cpu, win_f=int(FAST * 25))
    out = dict(p=p.cpu().numpy(), emb=emb.cpu().numpy(), emb5=emb5.cpu().numpy())
    SHARED.mkdir(parents=True, exist_ok=True)
    np.savez(f, **out)
    return out["p"], out["emb"], out["emb5"]


def right_fast(g, p):
    return float((g == p).mean())


# =========================================================================== variant 1: native


def bpwr(D, n_eff, iters=10):
    """CLEWS distance_tensor_redux 'bpwr-10' over the last two dims of D (..., q, L) (inf = padding): take the global
    min, retire its row and column, repeat; mean of the picks.  n_eff (...,) = min(10, q, L) picks per pair.  No
    random tie-break (CLEWS adds eps*rand)."""
    import torch

    sh = D.shape
    X = D.reshape(-1, sh[-2], sh[-1]).clone()
    ne = n_eff.reshape(-1)
    acc = torch.zeros(len(X), device=X.device, dtype=X.dtype)
    ar = torch.arange(len(X), device=X.device)
    for it in range(iters):
        v, i = X.reshape(len(X), -1).min(1)
        ok = it < ne
        acc += torch.where(ok, v, torch.zeros_like(v))
        r, c = i // sh[-1], i % sh[-1]
        X[ar, r, :] = float("inf")
        X[ar, :, c] = float("inf")
    return (acc / ne.clamp(min=1)).reshape(sh[:-2])


def native_song_dist(vid, win_s, hop_s, arr_song, songs):
    """(starts (W,), dist (W, S)) of the song-level CLEWS distance of every VOD window: bpwr-10 of the window's
    20 s/5 s shingles against each arrangement's shingles (nsqeuc), min over a song's arrangements."""
    if MODNAME in EXTERNAL:
        z = np.load(CACHE / f"nat_{vid}_{int(win_s)}_{int(hop_s)}.npz")
        starts, arr_d = z["starts"], z["arr_d"]
        sd = np.full((len(starts), len(songs)), np.inf, np.float32)
        si = {s: i for i, s in enumerate(songs)}
        for c, ar in enumerate(z["arr_ids"].tolist()):
            j = si[arr_song[int(ar)]]
            sd[:, j] = np.minimum(sd[:, j], arr_d[:, c])
        return starts, sd
    import torch

    q = torch.from_numpy(np.load(CACHE / f"vod_{vid}_native.npy").astype(np.float32)).cuda()
    R_ = torch.from_numpy(np.load(CACHE / "ref_native.npy").astype(np.float32)).cuda()
    ra = np.load(CACHE / "ref_native_arr.npy")
    if DIST == "nsqeuc":
        D = torch.cdist(q, R_).pow(2) / ZDIM  # nsqeuc: squared euclidean / dim
    else:  # "cos": 1 - cosine, tops.pairwise_distance_matrix(mode="cos")
        D = 1 - torch.nn.functional.normalize(q, dim=1, eps=1e-6) @ torch.nn.functional.normalize(R_, dim=1, eps=1e-6).T
    D = D.clamp(min=0)
    S = len(q)
    nps = int(round((win_s - WIN) / HOP)) + 1  # shingles per window
    last = max(0, S - nps) * HOP  # windows slide by hop_s; one more, flush with the end, covers the tail
    starts = np.arange(0, last + 1e-6, hop_s)
    if starts[-1] < last:
        starts = np.append(starts, last)
    j0 = (starts / HOP).astype(int)
    qn = np.minimum(nps, S - j0)  # windows at the end hold fewer shingles
    W = len(starts)
    rows = torch.from_numpy(np.minimum(j0[:, None] + np.arange(nps)[None], S - 1)).cuda()
    rmask = torch.from_numpy(np.arange(nps)[None] >= qn[:, None]).cuda()
    arrs = np.unique(ra)
    order = np.argsort([np.sum(ra == x) for x in arrs])  # pad chunks by similar length
    arr_d = torch.full((W, int(arrs.max()) + 1), float("inf"), device="cuda")
    pos = {int(x): np.nonzero(ra == x)[0] for x in arrs}
    chunk = 96
    for c0 in range(0, len(arrs), chunk):
        ch = arrs[order[c0 : c0 + chunk]]
        Lm = max(len(pos[int(x)]) for x in ch)
        cols = np.zeros((len(ch), Lm), np.int64)
        cm = np.ones((len(ch), Lm), bool)
        for i, x in enumerate(ch):
            p = pos[int(x)]
            cols[i, : len(p)], cm[i, : len(p)] = p, False
        cols_t, cm_t = torch.from_numpy(cols).cuda(), torch.from_numpy(cm).cuda()
        X = D[rows[:, None, :, None], cols_t[None, :, None, :]]  # (W, A, q, Lm)
        X.masked_fill_(rmask[:, None, :, None], float("inf"))
        X.masked_fill_(cm_t[None, :, None, :], float("inf"))
        La = torch.from_numpy((~cm).sum(1)).cuda()
        ne = torch.minimum(torch.minimum(torch.from_numpy(qn).cuda()[:, None], La[None]), torch.tensor(10, device="cuda"))
        arr_d[:, torch.from_numpy(ch).cuda()] = bpwr(X, ne)
    arr_d = arr_d.cpu().numpy()
    sd = np.full((W, len(songs)), np.inf, np.float32)
    si = {s: i for i, s in enumerate(songs)}
    for ar in arrs:
        j = si[arr_song[int(ar)]]
        sd[:, j] = np.minimum(sd[:, j], arr_d[:, int(ar)])
    return starts, sd


def native_cells(starts, sd, win_s, dur, songs):
    """Per 0.1 s cell: the covering window with the lowest top-1 distance gives (song, distance)."""
    n = int(round(dur / 0.1))
    best = np.full(n, np.inf)
    lab = np.full(n, -1)
    top = sd.argmin(1)
    td = sd[np.arange(len(sd)), top]
    for w, s in enumerate(starts):
        a, b = int(round(s / 0.1)), min(n, int(round((s + win_s) / 0.1)))
        seg = best[a:b] > td[w]
        best[a:b][seg] = td[w]
        lab[a:b][seg] = top[w]
    return lab, best


def cmd_native(a) -> None:
    R = repo_setup()
    from live_caught.range_eval import final_timeline
    from live_caught.singing import smooth_singing

    arr_song, *_ = arr_canonical()
    songs = sorted(set(arr_song.values()))
    songs_arr = np.array(songs, dtype=object)
    data = {}
    for win_s, hop_s in NAT_SETS:
        for vid in VODS:
            d = site(vid)
            dur = float(d["duration_s"])
            t = time.perf_counter()
            st, sd = native_song_dist(vid, win_s, hop_s, arr_song, songs)
            lab, best = native_cells(st, sd, win_s, dur, songs)
            n = len(lab)
            hand = R._grid_labels([R.Range(x["start_s"], x["end_s"], x["label"]) for x in d["hand"]], n)
            p, *_ = our_p(vid)
            sung = smooth_singing(p, 1, 10)
            data[(win_s, vid)] = dict(lab=lab, best=best, hand=hand, dur=dur, sung=sung, d=d)
            print(f"{VODS[vid]} {win_s:.0f}/{hop_s:.0f}: {len(st)} windows, {time.perf_counter() - t:.1f}s", flush=True)

    def pred_cells(x, t1, t2):
        song = np.where(x["lab"] >= 0, songs_arr[np.maximum(x["lab"], 0)], R.NOT_SINGING)
        return np.where(x["best"] < t1, song, np.where(x["best"] < t2, R.UNKNOWN, R.NOT_SINGING))

    def pred_c(x, t1):
        lab = np.where(x["best"] < t1, songs_arr[np.maximum(x["lab"], 0)], "")
        segs = [{"start_s": r.start, "end_s": r.end, "song_id": r.label} for r in ranges_from_cells(R, lab) if r.label]
        tl = {"segments": segs, "steps": [{"t": 2.0 * k, "p": float(v)} for k, v in enumerate(x["sung"])]}
        return final_timeline(tl, x["dur"])

    out = {}
    for win_s in [w for w, _ in NAT_SETS]:
        xs = [data[(win_s, v)] for v in DEV]
        allb = np.concatenate([x["best"][np.isfinite(x["best"])] for x in xs])
        qs = np.unique(np.quantile(allb, np.linspace(0, 1, 61)))
        qs = np.concatenate([qs, [np.inf]])
        # (b): song / Unknown / Not Singing by two thresholds
        best_b = max(((np.mean([right_fast(x["hand"], pred_cells(x, t1, t2)) for x in xs]), t1, t2)
                      for i, t1 in enumerate(qs) for t2 in qs[i:]), key=lambda z: z[0])
        # (a): one threshold, null = Not Singing
        best_a = max(((np.mean([right_fast(x["hand"], pred_cells(x, t1, t1)) for x in xs]), t1) for t1 in qs),
                     key=lambda z: z[0])
        # (c): one threshold, null split by our smoothed singing state (borrows our singing head)
        best_c = max(((np.mean([right_fast(x["hand"], R._grid_labels(pred_c(x, t1), len(x["lab"]))) for x in xs]), t1)
                      for t1 in qs[::2]), key=lambda z: z[0])
        tag = f"{win_s:.0f}"
        print(f"win {tag}: (b) right {best_b[0]:.4f} t1 {best_b[1]:.4f} t2 {best_b[2]:.4f}; "
              f"(a) right {best_a[0]:.4f} t {best_a[1]:.4f}; (c) right {best_c[0]:.4f} t1 {best_c[1]:.4f}")
        for name, fn in ((f"native_b_{tag}", lambda x: ranges_from_cells(R, pred_cells(x, best_b[1], best_b[2]))),
                         (f"native_a_{tag}", lambda x: ranges_from_cells(R, pred_cells(x, best_a[1], best_a[1]))),
                         (f"native_c_{tag}", lambda x: pred_c(x, best_c[1]))):
            od = OUT / name
            od.mkdir(parents=True, exist_ok=True)
            for vid in VODS:
                x = data[(win_s, vid)]
                rs = fn(x)
                rs = [r for r in rs if r.end > r.start]
                doc = {"video_id": vid, "title": x["d"]["title"], "duration_s": x["dur"], "model": name, "hop_s": 0.1,
                       "ranges": [{"start_s": round(r.start, 1), "end_s": round(r.end, 1), "label": r.label} for r in rs],
                       "thresholds": {"b": best_b[1:], "a": best_a[1], "c": best_c[1]}[name.split("_")[1]]}
                (od / f"{vid}.json").write_text(json.dumps(doc, ensure_ascii=False, default=float))
        out[tag] = {"b": [float(v) for v in best_b], "a": [float(v) for v in best_a], "c": [float(v) for v in best_c]}
    (OUT / "native_thresholds.json").write_text(json.dumps(out, indent=1))


# =========================================================================== variant 2: pipeline


def cmd_pipeline(a) -> None:
    """CLEWS embeddings in the v0.7.2 pipeline: the DB rows' 20 s windows centred on their 8 s windows replace the
    Stage-1 embeddings (L2-normalised, cosine), the VOD's 20 s windows centred on each 2 s step replace the step
    embeddings, and fast-lock's 5 s windows are repeat-padded to 20 s.  CLEWS's s1 is mapped affinely onto ours with
    two dev anchors; then the tracker thresholds are re-picked with tune.py's grid around v0.7.2's."""
    from dataclasses import replace

    import torch

    repo_setup()
    from live_caught import gpu_batch as GB
    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    from live_caught.pcm_cache import load_pcm_16k
    from live_caught.refine import refine_timeline
    from live_caught.signals import extract_multisignal
    from live_caught.singing import smooth_singing
    from live_caught.stream_replay import CTX, HOP_S, PIPELINE_OVERRIDES, TrackDB, VodTables, replay
    from live_caught.tracking import StreamTrackerConfig

    R = repo_setup()
    site_cfg = json.loads((ROOT / "configs/site_timelines.json").read_text())
    _, cat, db0, idx = arr_canonical()
    db = TrackDB(db0)
    assert np.array_equal(idx.arrangement_ids, np.load(SHARED / "db_row_aids.npy"))
    assert np.allclose(idx.offsets_s, np.load(SHARED / "db_row_offs.npy"))
    ours_E = idx.embeddings
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    vods = {}
    for vid in VODS:
        aud, _ = load_pcm_16k(AUDIO / f"{vid}.opus", None)
        cqt_np = fe.log_cqt(aud, cmvn=False)
        p, emb_o, emb5 = our_p(vid)
        n = len(emb_o)
        g = f = None
        if not a.ours:
            g = np.load(CACHE / f"vod_{vid}_grid.npy").astype(np.float32)
            f = np.load(CACHE / f"vod_{vid}_fast.npy").astype(np.float32)
            assert len(g) >= n and len(f) >= n, (vid, len(g), n)
            g = g[:n] / np.linalg.norm(g[:n], axis=1, keepdims=True)
            f = f[:n] / np.linalg.norm(f[:n], axis=1, keepdims=True)
        d = site(vid)
        vods[vid] = dict(cqt_np=cqt_np, p=p, n=n, ours=emb_o, ours5=emb5, grid=g, fast=f, d=d, dur=float(d["duration_s"]),
                         hand=[R.Range(x["start_s"], x["end_s"], x["label"]) for x in d["hand"]])

    def stage1(E, key, ctx, fast):
        idx.embeddings = E
        uuid_to_aids, ref_hub = GB.db_setup(idx)
        s1 = GB.Stage1Index(idx, ref_hub)
        res = {}
        for vid, v in vods.items():
            cqt = torch.from_numpy(v["cqt_np"]).cuda()
            e = torch.from_numpy(v[key]).cuda()
            by = {}
            if fast:
                by = {5: torch.from_numpy(v["fast"]).cuda()} if key == "grid" else {5: torch.from_numpy(v["ours5"]).cuda()}
            res[vid] = GB.prepare_vod(s1, cqt, e, ctx, by)
        del s1
        torch.cuda.empty_cache()
        return uuid_to_aids, res

    def anchors(vod_tabs, c=8):
        """(median top-1 s1 on hand Not Singing steps, median s1 of the right song on DB-song steps), ctx c."""
        neg, pos = [], []
        names = np.array([idx.idx_to_canonical_id.get(s, "") for s in range(int(idx.song_ids.max()) + 1)])
        for vid in DEV:
            vt = vod_tabs[vid]
            Q, QL, sid, aid, off, s1 = vt[c]
            sid, s1 = sid.cpu().numpy(), s1.cpu().numpy()
            n = len(sid)
            hand = R._grid_labels(vods[vid]["hand"], int(round(vods[vid]["dur"] / 0.1)))
            for k in range(n):
                cell = int(round((2 * k + 4) / 0.1))
                if cell >= len(hand):
                    break
                h = hand[cell]
                ok = sid[k] >= 0
                if h == R.NOT_SINGING and ok.any():
                    neg.append(s1[k][ok].max())
                elif R.label_class(h) == "song":
                    m = ok & (names[np.maximum(sid[k], 0)] == h)
                    if m.any():
                        pos.append(s1[k][m].max())
        return float(np.median(neg)), float(np.median(pos)), len(neg), len(pos)

    base_tr = site_cfg["tracker"]
    b = replace(StreamTrackerConfig(), **(PIPELINE_OVERRIDES | base_tr))

    def run(tabs, uuid_to_aids, cfg, ctx):
        bank = GB.RefBank(db.get_stage2_track, int(idx.arrangement_ids.max()) + 1)
        names = np.array([idx.idx_to_canonical_id.get(s, "") for s in range(int(idx.song_ids.max()) + 1)])
        csr = GB.sid_csr(idx, uuid_to_aids)
        outs, rights = {}, []
        for vid, v in vods.items():
            t = time.perf_counter()
            res = GB.align_vods([tabs[vid]], bank, csr, cfg, HOP_S)
            cands, align = GB.vod_tables(0, res, names, cfg)
            q = {c: VodTables.split_q(Q.cpu().numpy(), QL.cpu().numpy()) for c, (Q, QL, *_) in tabs[vid].items()}
            tl, _ = replay(VodTables(v["n"], q, cands, align), db, uuid_to_aids, cat, cfg, ctxs=tuple(ctx))
            sung = smooth_singing(v["p"], 1, 10)  # v0.7.2's switch bias
            tlv = {"segments": tl["segments"], "steps": [{"t": st["t"], "p": float(x)} for st, x in zip(tl["steps"], sung)]}
            rng, _ = refine_timeline(tlv, v["dur"], extract_multisignal(v["cqt_np"]), v["cqt_np"], db, uuid_to_aids)
            c = R.confusion(v["hand"], rng, v["dur"])
            rights.append(sum(c["cells"][k, k] for k in R.CLASSES) / v["dur"])
            outs[vid] = {"video_id": vid, "title": v["d"]["title"], "duration_s": v["dur"], "hop_s": HOP_S,
                         "segments": tl["segments"], "live": tl.get("live"),
                         "ranges": [{"start_s": round(x.start, 1), "end_s": round(x.end, 1), "label": x.label} for x in rng],
                         "wall_s": round(time.perf_counter() - t, 1)}
        return float(np.mean([r for vid, r in zip(vods, rights) if vid in DEV])), outs

    if a.ours:  # harness check: our own embeddings through this wrapper must give v0.7.2's ranges
        ctx = {5: 1} | dict(CTX)
        uuid_to_aids, tabs = stage1(ours_E, "ours", ctx, True)
        r, outs = run(tabs, uuid_to_aids, b, ctx)
        ref = json.loads((RELEASES / f"{OURS}.json").read_text(encoding="utf-8"))
        for vid in vods:  # the timeline builder rounds the stream length to whole seconds, the labels do not
            outs[vid]["ranges"][-1]["end_s"] = min(outs[vid]["ranges"][-1]["end_s"], ref[vid]["ranges"][-1]["end_s"])
        same = {vid: outs[vid]["ranges"] == ref[vid]["ranges"] for vid in vods}
        print(f"ours through the wrapper: right {r:.4f}; ranges identical to eval/releases/{OURS}.json: {same}")
        if not all(same.values()):
            for vid in vods:
                x, y = outs[vid]["ranges"], ref[vid]["ranges"]
                print(vid, len(x), len(y), [(u, w) for u, w in zip(x, y) if u != w][:3])
            raise SystemExit("harness does not reproduce v0.7.2")
        return

    cl = np.load(CACHE / "db_rows.npy").astype(np.float32)
    cl /= np.linalg.norm(cl, axis=1, keepdims=True)
    ctx8 = {8: 1}
    _, ours_tabs = stage1(ours_E, "ours", ctx8, False)
    a_o = anchors(ours_tabs)
    _, cl_tabs = stage1(cl, "grid", ctx8, False)
    a_c = anchors(cl_tabs)
    sc = (a_o[1] - a_o[0]) / (a_c[1] - a_c[0])
    off = a_o[0] - sc * a_c[0]
    print(f"s1 anchors ours neg {a_o[0]:.4f} pos {a_o[1]:.4f} (n {a_o[2]}/{a_o[3]}); "
          f"CLEWS neg {a_c[0]:.4f} pos {a_c[1]:.4f} (n {a_c[2]}/{a_c[3]}); map s1' = {sc:.4f} s1 + {off:.4f}", flush=True)
    del ours_tabs, cl_tabs

    grid = [{}]
    for dd in (-.2, -.1, .1):
        grid.append(dict(strong_lock_score=b.strong_lock_score + dd, confirm_lock_score=b.confirm_lock_score + dd))
    for dd in (-.4, -.2, .2):
        grid.append(dict(strong_lock_peak_z=b.strong_lock_peak_z + dd, confirm_lock_peak_z=b.confirm_lock_peak_z + dd))
    grid += [dict(stay_peak_z=1.9), dict(stay_peak_z=1.6), dict(hold_peak_z=1.8, hold_score=.85)]
    summary = {"anchors": {"ours": a_o, "clews": a_c, "scale": sc, "offset": off}, "grid": grid, "runs": {}}
    for fast in ([True, False] if not a.fast_only else [True]):
        ctx = ({5: 1} if fast else {}) | dict(CTX)
        uuid_to_aids, tabs = stage1(cl, "grid", ctx, fast)
        for vt in tabs.values():
            for c in vt:
                vt[c] = (*vt[c][:5], vt[c][5] * sc + off)
        best = None
        for gi, over in enumerate(grid):
            r, outs = run(tabs, uuid_to_aids, replace(b, **over), ctx)
            print(f"fast={fast} grid {gi} {over}: right {r:.4f}", flush=True)
            summary["runs"].setdefault(str(fast), []).append({"over": over, "right": r})
            if best is None or r > best[0]:
                best = (r, gi, outs)
        name = "pipeline" if fast else "pipeline_nofast"
        od = OUT / name
        od.mkdir(parents=True, exist_ok=True)
        for vid, doc in best[2].items():
            doc |= {"model": MODNAME, "tracker": base_tr | grid[best[1]], "s1_map": [sc, off], "fast_lock": fast}
            (od / f"{vid}.json").write_text(json.dumps(doc, ensure_ascii=False))
        summary[name] = {"right": best[0], "grid": best[1], "over": grid[best[1]]}
        print(f"{name}: picked grid {best[1]} {grid[best[1]]} right {best[0]:.4f}", flush=True)
        del tabs
        torch.cuda.empty_cache()
    (OUT / "pipeline_summary.json").write_text(json.dumps(summary, indent=1, default=float))


# =========================================================================== score


ROWS = (("overall", "Overall"), ("right", "Time labelled correctly"), ("db_found", "Database songs found"),
        ("unk_marked", "Songs outside the database flagged"), ("no_misid", "No misidentification"),
        ("no_false", "No false alarm"), ("bscore", "Boundary score"), ("one_piece", "Songs found in one piece"))


def _tag(name):
    """Window tag (s) of the native (b) column of a model: its first NAT_SETS entry (CLEWS 120, CQTNet 150, ...)."""
    return str(int(ALL[name]["nat"][0][0]))


def _done(name):
    select_model(name)
    dirs = [f"native_b_{_tag(name)}"] + ([] if name in EXTERNAL else ["pipeline"])
    return all((OUT / d / f"{v}.json").exists() for d in dirs for v in VODS)


def cmd_score(_a) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    repo_setup()
    from score_site_eval import POSITIONS as BOUNDARIES, TRUST, ranges, rows

    names_m = [m for m in ALL if _done(m)]
    systems, foot = [("v0.7.2", RELEASES / f"{OURS}.json"), (NEWEST, RELEASES / f"{NEWEST}.json")], []
    for m in names_m:
        select_model(m)
        lab, t = ALL[m]["label"], _tag(m)
        systems += [(f"{lab}-native", OUT / f"native_b_{t}")]
        if m not in EXTERNAL:
            systems.append((f"{lab}-in-pipeline", OUT / "pipeline"))
        for w, _h in ALL[m]["nat"]:
            for k in "bac":
                if (k, int(w)) != ("b", int(t)):
                    foot.append((f"{lab} ({k}) {int(w)}s", OUT / f"native_{k}_{int(w)}"))
        if m not in EXTERNAL:
            foot.append((f"{lab} pipe no-fast", OUT / "pipeline_nofast"))
    legend = [
        f"{NEWEST} searches its own DB (910 songs, 1,327 arrangements); every other column searches the v0.6.0 DB "
        "(912 songs, 1,376 arrangements).",
        "X-native = (b): the model alone, bpwr-10 over shingle windows at 30 s hop (CLEWS and CoverHunterC 120 s windows of "
        "20 s shingles at 5 s hop; CQTNet, DVINet+, ByteCover2x one 150 s shingle per window), distance min over "
        "arrangements; song if d < t1, Unknown if t1 <= d < t2, else Not Singing.",
        "(a) the model alone, one threshold: song if d < t, else Not Singing (null maps to Not Singing).",
        "(c) the model's distance + our singing head -- borrows our singing head: song if d < t, else Unknown/Not Singing "
        "from our smoothed v0.6.0 singing state, through range_eval.final_timeline.",
        "'NNs' = the same with NN-second windows (CLEWS and CoverHunterC: 20 s windows at 5 s hop, one shingle per window).",
        "pipe no-fast = X-in-pipeline with the 5 s fast-lock context off.",
        "Re-MOVE-native and hashprint-native have no in-pipeline column: Re-MOVE = 120 s windows at 30 s hop (180 s in the "
        "footer), 1 - cosine of the window's embedding against each arrangement's whole-recording embedding (setlist_id); "
        "hashprint = 6 s windows at 3 s hop (20 s at 5 s hop in the footer), 1 - max bit agreement over reference "
        "offsets and +-4 quarter-tone shifts; both min over arrangements, then the same (b)/(a)/(c) rules.",
        "X-in-pipeline: the model's embeddings replace ours in Stage-1 (DB rows and VOD steps; windows of the model's own "
        "shingle length, 20 s or 150 s, centred on the 8 s ones and clamped at the audio ends; fast-lock 5 s padded to the "
        "shingle length with the model's pad mode, a handicap for every model); Stage-2, tracker, singing head and "
        "refine are v0.7.2's (the singing head is ours in these columns too).",
    ]
    clamp = lambda v: max(-1.0, min(1.0, v))  # noqa: E731
    res = {}
    for name, d in systems + foot:
        if not d.exists():
            continue
        ours = json.loads(d.read_text(encoding="utf-8")) if d.is_file() else None
        per = []
        for vid in VODS:
            s = site(vid)
            p = ours[vid] if ours else json.loads((d / f"{vid}.json").read_text(encoding="utf-8"))
            per.append(rows(ranges(s["hand"]), ranges(p["ranges"]), float(s["duration_s"])))
        mu = {k: float(np.mean([r[k] for r in per])) for k in per[0]}
        mu["overall"] = float(np.mean([clamp(mu[k]) for k in TRUST]) / 2 + np.mean([clamp(mu[k]) for k in BOUNDARIES]) / 2)
        # Version-ID models have no boundary detection, so the site compares them on Trust alone.
        mu["trust"] = float(np.mean([clamp(mu[k]) for k in TRUST]))
        res[name] = mu
    print("mean over the recordings of LiveSingRangeEval: A1, A2 (dev; thresholds of every column picked on these two) and "
          "y6AVt4Q3aCg (test)")
    main_names = [n for n, _ in systems if n in res]
    foot_names = [n for n, _ in foot if n in res]
    for grp in [main_names[i : i + 4] for i in range(0, len(main_names), 4)] + [foot_names[i : i + 4] for i in range(0, len(foot_names), 4)]:
        w = max(len(n) for n in grp) + 2  # column width follows the longest header of the group, so headers never run together
        print(f"{'':38s}" + "".join(f"{n:>{w}s}" for n in grp))
        for k, lab in ROWS:
            print(f"{lab:38s}" + "".join(f"{res[n][k] * 100:>{w}.1f}" for n in grp))
        print(f"{'Trust (mean of the Trust rows)':38s}" + "".join(f"{res[n]['trust'] * 100:>{w}.1f}" for n in grp))
        print()
    for line in legend:
        print("  " + line)
    print()
    for ver, want in (("v0.7.2", [63.3, 88.1, 78.1, 82.7, 100, 42.6, 17.2, 79.6]),
                      (NEWEST, [66.3, 88.0, 80.8, 95.2, 100, 33.9, 20.3, 85.6])):
        got = [round(res[ver][k] * 100, 1) for k, _ in ROWS]
        print(f"{ver} matches README:", got == want, got)
    print()
    for m in names_m:
        select_model(m)
        score_notes(m)
    select_model("clews")


def score_notes(m="clews") -> None:
    """Thresholds and cost lines of one model, read from the files the other subcommands wrote."""
    def ms(c, k):
        return f"{c[k]['median_ms']:.2f} ms ({c[k]['min']:.2f}-{c[k]['max']:.2f}, n={c[k]['n']})"

    sz = json.loads((OUT / "sizes.json").read_text()) if (OUT / "sizes.json").exists() else {}
    sh_ = json.loads((RESULTS / "ours" / "sizes.json").read_text())  # the release DB's size, frozen
    lab, t = ALL[m]["label"], _tag(m)
    if m in EXTERNAL:
        return score_notes_external(m, lab, t)
    th = json.loads((OUT / "native_thresholds.json").read_text()) if (OUT / "native_thresholds.json").exists() else None
    ps = json.loads((OUT / "pipeline_summary.json").read_text()) if (OUT / "pipeline_summary.json").exists() else None
    print(f"=== {lab} ({m}): shingle {WIN:.0f} s, native hop {MODELS[m]['nat'][0][1]:.0f} s, distance {DIST} ===")
    print("How thresholds were picked (all on dev A1+A2; the test recording is only scored):")
    if m == "clews":
        print("  v0.7.2: as shipped (configs/site_timelines.json), tuned on A1+A2 with scripts/tune.py's grid, max mean right.")
    if th and t in th:
        b, a_, c = th[t]["b"], th[t]["a"], th[t]["c"]
        print(f"  {lab}-native: bpwr-10 song distance (min over arrangements) per {t} s/30 s window; t1/t2 = the pair of "
              f"61 pooled distance quantiles maximising mean right (t1 {b[1]:.4f}, t2 {b[2]:.4f}, right {b[0]:.4f}); "
              f"(a) one quantile ({a_[1]:.4f}); (c) one quantile ({c[1]:.4f}) + our smoothed singing state.")
    if ps:
        an = ps["anchors"]
        print(f"  {lab}-in-pipeline: s1 mapped affinely so the model's (median top-1 s1 on hand Not-Singing steps, median "
              f"right-song s1 on DB-song steps) at ctx 8 land on ours ({an['clews'][0]:.4f}, {an['clews'][1]:.4f}) -> "
              f"({an['ours'][0]:.4f}, {an['ours'][1]:.4f}); then the tracker was picked from {len(ps['grid'])} configs "
              f"around v0.7.2's by max mean right: {ps['pipeline']['over'] or 'v0.7.2 as is'} "
              f"(right {ps['pipeline']['right']:.4f}); fast-lock off: {ps.get('pipeline_nofast', {}).get('over')} "
              f"(right {ps.get('pipeline_nofast', {}).get('right', float('nan')):.4f}).")
    co_p = RESULTS / "ours" / "cost_ours.json"
    co = json.loads(co_p.read_text()) if co_p.exists() else None
    cc_p = OUT / ("cost_clews.json" if m == "clews" else "cost.json")
    cc = json.loads(cc_p.read_text()) if cc_p.exists() else None
    es = json.loads((OUT / "embed_stats.json").read_text()) if (OUT / "embed_stats.json").exists() else None
    if m == "clews":
        print("Cost (median of alternating runs, range in brackets; torch fp32 on CPU, one thread):")
        e_bytes = sh_["db_q_embs_bytes"]  # Stage-1 rows, 164277 x 128 int8
        if co:
            print(f"  ours v0.6.0: {co['params'] / 1e6:.2f}M params (+{co['head_params'] / 1e3:.0f}k singing head), "
                  f"{co['emb_dim']}-d, per 8 s window: GPU {ms(co, 'gpu_b16')} at batch 16, {ms(co, 'gpu_b1')} at batch 1; "
                  f"CPU 1-thread torch {ms(co, 'cpu1_b1')} + frontend {ms(co, 'cpu1_frontend_8s')}; "
                  f"release ONNX QUInt8 CPU 1-thread {co['release_onnx_quint8_cpu1_ms']} ms (README). "
                  f"DB {sh_['db_bytes'] / 1e6:.0f} MB on disk (whole release npz incl. Stage-2 tracks; Stage-1 int8 matrix {e_bytes / 1e6:.0f} MB).")
    if cc:
        k_b = next(k for k in cc if k.startswith("gpu_b") and k != "gpu_b1")
        print(f"  {lab} dvi-{m}: {cc['params_excl_cqt'] / 1e6:.2f}M params (+{cc['cqt_kernel_elems'] / 1e6:.2f}M CQT "
              f"kernel elems), {cc['emb_dim']}-d, per {WIN:.0f} s window (CQT inside): GPU {ms(cc, k_b)} at batch "
              f"{k_b[5:]}, {ms(cc, 'gpu_b1')} at batch 1; CPU 1-thread {ms(cc, 'cpu1_b1')} "
              f"(CQT {ms(cc, 'cpu1_b1_cqt_only')}, network {ms(cc, 'cpu1_b1_embed_only')}). Checkpoint "
              f"{sz['checkpoint_bytes'] / 1e6:.0f} MB, weights {sz['weights_bytes'] / 1e6:.0f} MB.")
        if "ref_native_bytes" in sz:
            print(f"    native DB ({WIN:.0f} s shingles at {MODELS[m]['nat'][0][1]:.0f}/{HOP:.0f} s hop of all 1376 arrangements, fp16): "
                  f"{sz['ref_native_bytes'] / 1e6:.0f} MB; per-row DB for the in-pipeline column (164277 x {ZDIM} fp16): {sz['db_rows_bytes'] / 1e6:.0f} MB.")
        if es and m == "clews":  # the other models were embedded in resumable chunks; their stats file only holds the last one
            print(f"    full embed run (batch {es.get('bs', 16)}, GPU): {es['windows']} windows in {es['wall_s'] / 60:.1f} min "
                  f"({es['wall_s'] / es['windows'] * 1000:.2f} ms/window incl. decode), peak alloc "
                  f"{es['peak_gpu_alloc_mib']:.0f} MiB.")
        g1 = cc["cpu1_b1"]["median_ms"]
        nwin = 3600 / HOP
        print(f"  {lab}-native per hour of stream: {nwin:.0f} shingles of {WIN:.0f} s ({HOP:.0f} s hop) -> CPU 1-thread "
              f"{nwin * g1 / 1000:.0f} s of embedding, plus bpwr against 1376 arrangements per window.")
        print(f"  {lab}-in-pipeline per hour: 1800 steps x 2 windows ({WIN:.0f} s grid + 5 s fast-lock padded) -> "
              f"CPU 1-thread {3600 * g1 / 1000:.0f} s; plus our 8 s model for the singing head, counted separately.")
    print()


def score_notes_external(m, lab, t) -> None:
    """Thresholds and cost lines of a model of EXTERNAL (cost.json written by its own script)."""
    e = EXTERNAL[m]
    th = json.loads((OUT / "native_thresholds.json").read_text()) if (OUT / "native_thresholds.json").exists() else None
    print(f"=== {lab} ({m}): native window {t} s at {e['nat'][0][1]:.0f} s hop, distance {e['dist']} ({e['script']}) ===")
    print("How thresholds were picked (all on dev A1+A2; the test recording is only scored):")
    if th and t in th:
        b, a_, c = th[t]["b"], th[t]["a"], th[t]["c"]
        print(f"  {lab}-native: {e['desc']}, min over a song's arrangements, per {t} s/{e['nat'][0][1]:.0f} s window; "
              f"t1/t2 = the pair of 61 pooled distance quantiles maximising mean right (t1 {b[1]:.4f}, t2 {b[2]:.4f}, "
              f"right {b[0]:.4f}); (a) one quantile ({a_[1]:.4f}); (c) one quantile ({c[1]:.4f}) + our smoothed singing state.")
    cp = OUT / "cost.json"
    if cp.exists():
        c = json.loads(cp.read_text())
        print(f"Cost (median of {c['runs']} alternating runs, range in brackets; CPU, one thread):")
        for line in c["lines"]:
            print("  " + line)
    print()


# =========================================================================== fetch / freeze (repo env)


class _RangeFile(io.RawIOBase):
    """Read-only seekable view of a URL through HTTP Range requests, so zipfile reads one member of a multi-GB zip."""

    def __init__(self, url: str):
        import urllib.request

        self.url, self.pos = url, 0
        self._blk, self._blk_lo = b"", 0
        self._rq = urllib.request
        self.n = int(self._rq.urlopen(self._rq.Request(url, method="HEAD")).headers["Content-Length"])

    def seekable(self):
        return True

    def readable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = {0: off, 1: self.pos + off, 2: self.n + off}[whence]
        return self.pos

    def _get(self, start: int, end: int) -> bytes:
        import urllib.error

        for wait in (2, 5, 15, 45, 120, None):  # Zenodo answers 429 to bursts of requests
            try:
                return self._rq.urlopen(self._rq.Request(self.url, headers={"Range": f"bytes={start}-{end}"})).read()
            except urllib.error.HTTPError as e:
                if e.code not in (429, 500, 502, 503) or wait is None:
                    raise
                time.sleep(wait)

    def readinto(self, b):
        if self.pos >= self.n:
            return 0
        lo, hi = self._blk_lo, self._blk_lo + len(self._blk)
        if not lo <= self.pos < hi:  # one 16 MiB request per block, so a 150 MB member costs ~10 requests
            end = min(self.pos + (16 << 20), self.n) - 1
            self._blk, self._blk_lo = self._get(self.pos, end), self.pos
            lo = self.pos
        off = self.pos - lo
        d = self._blk[off : off + len(b)]
        b[: len(d)] = d
        self.pos += len(d)
        return len(d)


def cmd_fetch(a) -> None:
    """The sony/clews code at the pinned commit, and per model its checkpoint + configuration.yaml out of the Zenodo
    zip by Range requests on the central directory (the zips are 0.5-8.9 GB, each holds a dvi- and an shs- model).
    The checkpoint's sha256 must equal models.json; a mismatch deletes the file and stops."""
    import subprocess
    import zipfile

    repo = _MANIFEST["clews_repo"]
    if not REPO.exists():
        REPO.parent.mkdir(parents=True, exist_ok=True)
        subprocess.run(["git", "clone", repo["url"], str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "checkout", "--detach", repo["commit"]], check=True)
    for name in (list(MODELS) if a.all else [a.model]):
        m = MODELS[name]
        d = ART / "models" / name
        d.mkdir(parents=True, exist_ok=True)
        url = f"{_MANIFEST['zenodo_record']}/files/{m['zip']}?download=1"
        with zipfile.ZipFile(io.BufferedReader(_RangeFile(url), 1 << 20)) as z:
            for member, dst in ((m["config_member"], d / "configuration.yaml"), (m["checkpoint_member"], d / "checkpoint_best.ckpt")):
                if dst.exists() and (dst.name != "checkpoint_best.ckpt" or sha256(dst) == m["checkpoint_sha256"]):
                    print("have", dst)
                    continue
                print("fetch", url, member, flush=True)
                with z.open(member) as src, open(dst, "wb") as out:
                    shutil.copyfileobj(src, out, 1 << 22)
        got = sha256(d / "checkpoint_best.ckpt")
        if got != m["checkpoint_sha256"]:
            (d / "checkpoint_best.ckpt").unlink()
            raise SystemExit(f"{name}: checkpoint sha256 {got} != {m['checkpoint_sha256']}")
        print(name, "checkpoint sha256 ok", got)


def cmd_freeze(_a) -> None:
    """Copy what `score` needs from the big files into results/ (sizes, embed stats) and record the inputs."""
    import platform
    import subprocess
    import zipfile

    for name in MODELS:
        select_model(name)
        if not OUT.exists():
            continue
        sz = {"checkpoint_bytes": CKPT.stat().st_size, "weights_bytes": SD.stat().st_size}
        for k, f in (("ref_native_bytes", "ref_native.npy"), ("db_rows_bytes", "db_rows.npy")):
            if (CACHE / f).exists():
                sz[k] = (CACHE / f).stat().st_size
        (OUT / "sizes.json").write_text(json.dumps(sz, indent=1) + "\n")
        if (CACHE / "embed_stats.json").exists():
            shutil.copyfile(CACHE / "embed_stats.json", OUT / "embed_stats.json")
    with zipfile.ZipFile(DB) as z:
        qb = z.getinfo("q_embs.npy").file_size
    (RESULTS / "ours").mkdir(parents=True, exist_ok=True)
    (RESULTS / "ours" / "sizes.json").write_text(json.dumps({"db_bytes": DB.stat().st_size, "db_q_embs_bytes": qb}, indent=1) + "\n")
    import torch

    gt = {v: sha256(ROOT / "eval/live_sing_range" / f"{v}.json") for v in VODS}
    inputs = {
        "release_db": {"file": DB.name, "sha256": sha256(DB)},
        "works": {"file": WORKS.name, "sha256": sha256(WORKS)},
        "our_encoder": {"file": MODEL.name, "sha256": sha256(MODEL)},
        "ground_truth": {f"eval/live_sing_range/{v}.json": h for v, h in gt.items()},
        "clews_repo_commit": subprocess.run(["git", "-C", str(REPO), "rev-parse", "HEAD"], capture_output=True, text=True).stdout.strip(),
        "gpu": subprocess.run(["nvidia-smi", "--query-gpu=name,driver_version", "--format=csv,noheader"], capture_output=True, text=True).stdout.strip(),
        "repo_env": {"python": platform.python_version(), "torch": torch.__version__},
        "baseline_env": "benchmarks/same-db-baselines/uv.lock (python 3.11, torch 2.3.1+cu121)",
    }
    (HERE / "inputs.json").write_text(json.dumps(inputs, indent=1) + "\n")
    print(json.dumps(inputs, indent=1))


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="clews", choices=list(ALL),
                    help="which Zenodo 15045900 checkpoint, or an EXTERNAL model (native and score only)")
    ap.add_argument("--artifacts", default=None, help="gitignored data directory (default $LC_BENCH_ARTIFACTS or artifacts/benchmarks/same-db-baselines)")
    sp = ap.add_subparsers(dest="cmd", required=True)
    f = sp.add_parser("fetch")
    f.add_argument("--all", action="store_true", help="all five models, not just --model")
    sp.add_parser("freeze")
    sp.add_parser("refs")
    sp.add_parser("convert")
    e = sp.add_parser("embed")
    e.add_argument("--refs", type=int, default=0, help="first N arrangements only (measurement)")
    e.add_argument("--vod-s", type=float, default=None, help="first S seconds of each VOD only (measurement)")
    e.add_argument("--vod", default=None)
    e.add_argument("--vod-only", action="store_true")
    e.add_argument("--bs", type=int, default=64)
    e.add_argument("--workers", type=int, default=8)
    e.add_argument("--out", default=None)
    e.add_argument("--max-gib", type=float, default=4.0, help="abort when peak torch allocation passes this")
    e.add_argument("--max-min", type=float, default=45.0, help="abort when wall time passes this")
    m = sp.add_parser("measure")
    m.add_argument("--bs", type=int, default=64)
    m.add_argument("--runs", type=int, default=5)
    mo = sp.add_parser("measure-ours")
    mo.add_argument("--release", default="v0.6.0", help="release whose encoder and singing head are timed")
    mo.add_argument("--bs", type=int, default=16)
    mo.add_argument("--runs", type=int, default=5)
    sp.add_parser("native")
    pp = sp.add_parser("pipeline")
    pp.add_argument("--fast-only", action="store_true")
    pp.add_argument("--ours", action="store_true", help="harness check: reproduce v0.7.2 with our embeddings")
    sp.add_parser("score")
    a = ap.parse_args()
    global ART, REPO, SHARED
    if a.artifacts:
        ART = Path(a.artifacts).resolve()
        REPO, SHARED = ART / "clews-repo", ART / "shared"
    select_model(a.model)
    {"fetch": cmd_fetch, "freeze": cmd_freeze, "refs": cmd_refs, "convert": cmd_convert, "embed": cmd_embed, "measure": cmd_measure, "measure-ours": cmd_measure_ours, "native": cmd_native,
     "pipeline": cmd_pipeline, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
