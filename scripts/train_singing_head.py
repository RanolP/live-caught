"""Train a singing / not-singing head on the frozen CQT-ResNet-P embedding.

Data (open/clean only): cached DB source CQTs (Original / Karaoke MR) + LibriSpeech dev-clean CQTs.
Positives: Original, Original + low-gain speech.  Negatives: speech, speech + low-gain MR, silence/noise.
MR-alone chunks are excluded.  Train/val split by song_id (speech split by clip).
Never touches data/demo_vods.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
import train_db_only as t  # noqa: E402
from live_caught.catalog import SongCatalog  # noqa: E402
from live_caught.frontend import LogFreqConfig, LogFreqFrontend  # noqa: E402
from live_caught.models import CQTResNetPrecision  # noqa: E402
from live_caught.singing import build_head  # noqa: E402

W = 200  # 8 s at 25 fps
TYPES = ["original", "original_speech", "speech", "speech_mr", "silence"]
POS = {"original", "original_speech"}
SCRATCH = Path("/tmp/claude-1000/-home-ranolp-Projects-RanolP-live-caught/f417b719-de59-409d-b865-158bcf836137/scratchpad/singing")
CKPT = ROOT / "artifacts/singing_head/singing_head_v1.pt"
MODEL = ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt"


def is_val(key: str) -> bool:
    return int(hashlib.sha1(key.encode()).hexdigest()[:8], 16) % 5 == 0  # ~20 %


def to_pow(x):  # inverse of log1p(100 * p)
    return np.expm1(x.astype(np.float32)) / 100.0


def to_log(p):
    return np.log1p(np.maximum(p, 0) * 100.0).astype(np.float32)


def mix(a, b, amp):  # a dominant, b at amplitude gain `amp` (power gain amp**2)
    return to_log(to_pow(a) + (amp ** 2) * to_pow(b))


def build_chunks(args):
    rng = np.random.default_rng(args.seed)
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    cat = SongCatalog.load(t.WORKS_PATH)
    ex = t.discover_eval_song_ids(cat)
    tracks = {"train": {"original": [], "karaoke_mr": []}, "val": {"original": [], "karaoke_mr": []}}
    for l in t.SOURCES_PATH.read_text().splitlines():
        if not l.strip():
            continue
        r = json.loads(l)
        if r["song_id"] in ex:
            continue
        p = t.url_cache_path(r["url"])
        if not p.exists():
            continue
        a = np.load(p, mmap_mode="r")
        if a.shape[1] < W:
            continue
        tracks["val" if is_val(r["song_id"]) else "train"][r["kind"]].append((r["song_id"], a))
    speech = {"train": [], "val": []}
    for i, p in enumerate(sorted(t.SPEECH_CQT_CACHE.glob("*.npy"))):
        speech["val" if is_val(p.name) else "train"].append(np.load(p).astype(np.float32))

    def rand_crop(a):
        s = int(rng.integers(0, a.shape[1] - W + 1))
        return np.asarray(a[:, s : s + W], dtype=np.float32)

    def rand_speech(sp):
        while True:
            a = sp[int(rng.integers(len(sp)))]
            if a.shape[1] >= W:
                return rand_crop(a)

    X, meta = [], []
    n = {"train": dict(original=6000, original_speech=3000, speech=2000, speech_mr=3000, silence=1000),
         "val": dict(original=1500, original_speech=750, speech=500, speech_mr=750, silence=250)}
    for split in ("train", "val"):
        og, mr, sp = tracks[split]["original"], tracks[split]["karaoke_mr"], speech[split]
        for ty, cnt in n[split].items():
            for _ in range(cnt):
                sid = ""
                if ty == "original":
                    sid, a = og[int(rng.integers(len(og)))]
                    x = rand_crop(a)
                elif ty == "original_speech":
                    sid, a = og[int(rng.integers(len(og)))]
                    x = mix(rand_crop(a), rand_speech(sp), rng.uniform(0.1, 0.5))
                elif ty == "speech":
                    x = rand_speech(sp)
                elif ty == "speech_mr":
                    sid, a = mr[int(rng.integers(len(mr)))]
                    x = mix(rand_speech(sp), rand_crop(a), rng.uniform(0.1, 0.4))
                else:
                    aud = rng.standard_normal(W * 640 + 2048).astype(np.float32) * 10 ** rng.uniform(-4, -2)
                    if rng.random() < 0.3:
                        aud += 10 ** rng.uniform(-4, -2.5) * np.sin(2 * np.pi * 50 * np.arange(len(aud)) / 16000).astype(np.float32)
                    x = fe.log_cqt(aud, cmvn=False)[:, :W]
                    if x.shape[1] < W:
                        x = np.pad(x, ((0, 0), (0, W - x.shape[1])), mode="edge")
                X.append(x.astype(np.float16))
                meta.append((split, ty, sid))
    return np.stack(X), meta


@torch.no_grad()
def embed(X, bs=128):
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(torch.load(MODEL, map_location="cuda", weights_only=True))
    E, P = [], []
    for a in range(0, len(X), bs):
        s = X[a : a + bs].astype(np.float32)
        s = (s - s.mean(axis=(1, 2), keepdims=True)) / (s.std(axis=(1, 2), keepdims=True) + 1e-4)  # as gpu_batch.encode_gpu
        x = torch.from_numpy(s[:, None]).cuda()
        with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            h = model.time_pool(model.freq_pool(model.stages(model.stem(x))))
            z = torch.nn.functional.normalize(model.head(h), p=2, dim=-1)
        E.append(z.float().cpu().numpy())
        P.append(h.float().cpu().numpy())
    print("gpu_peak_mb", torch.cuda.max_memory_allocated() // 2**20, flush=True)
    return np.concatenate(E), np.concatenate(P)


def fit(kind, Xtr, ytr, w, epochs=200, seed=0):
    torch.manual_seed(seed)
    net = build_head(kind, Xtr.shape[1])
    opt = torch.optim.AdamW(net.parameters(), lr=3e-3, weight_decay=1e-3)
    X, y, w = map(torch.from_numpy, (Xtr, ytr, w))
    for _ in range(epochs):
        net.train()
        perm = torch.randperm(len(X))
        for i in range(0, len(X), 512):
            b = perm[i : i + 512]
            loss = (nn.functional.binary_cross_entropy_with_logits(net(X[b]).squeeze(-1), y[b], reduction="none") * w[b]).mean()
            opt.zero_grad(); loss.backward(); opt.step()
    return net.eval()


def metrics(prob, types, y):
    from scipy.stats import rankdata
    r = rankdata(prob); npos = y.sum(); nneg = len(y) - npos
    auc = (r[y == 1].sum() - npos * (npos + 1) / 2) / (npos * nneg)
    out = {"roc_auc": float(auc), "acc_at_0_5": float(((prob >= 0.5) == (y == 1)).mean()), "fpr": {}, "recall": {}}
    for ty in TYPES:
        m = types == ty
        out["recall" if ty in POS else "fpr"][ty] = float((prob[m] >= 0.5).mean())
    sp = prob[types == "speech"]
    out["speech_fpr_by_thr"] = {str(th): float((sp >= th).mean()) for th in (0.5, 0.7, 0.9)}
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--eval-only", action="store_true")
    ap.add_argument("--seed", type=int, default=2026)
    ap.add_argument("--rebuild", action="store_true")
    args = ap.parse_args()
    npz = SCRATCH / "emb.npz"
    SCRATCH.mkdir(parents=True, exist_ok=True)
    if args.rebuild or not npz.exists():
        t0 = time.perf_counter()
        X, meta = build_chunks(args)
        print(f"built {len(X)} chunks in {time.perf_counter()-t0:.0f}s", flush=True)
        t0 = time.perf_counter()
        E, P = embed(X)
        print(f"embedded in {time.perf_counter()-t0:.0f}s", flush=True)
        np.savez(npz, E=E, P=P, split=np.array([m[0] for m in meta]), ty=np.array([m[1] for m in meta]), sid=np.array([m[2] for m in meta]))
    d = np.load(npz)
    E, P, split, ty = d["E"], d["P"], d["split"], d["ty"]
    y = np.isin(ty, list(POS)).astype(np.float32)
    tr, va = split == "train", split == "val"
    print("counts", {s: {k: int(((split == s) & (ty == k)).sum()) for k in TYPES} for s in ("train", "val")})
    if not args.eval_only:
        # class-balanced weights
        w = np.where(y == 1, 0.5 / y[tr].mean(), 0.5 / (1 - y[tr].mean())).astype(np.float32)
        res = {}
        for name, F, kind in [("emb_logistic", E, "logistic"), ("emb_mlp", E, "mlp"), ("prepool_mlp", P, "mlp")]:
            net = fit(kind, F[tr], y[tr], w[tr])
            with torch.no_grad():
                pr = torch.sigmoid(net(torch.from_numpy(F[va])).squeeze(-1)).numpy()
            res[name] = (net, kind, metrics(pr, ty[va], y[va]))
            print(name, json.dumps(res[name][2]), flush=True)
        net, kind, m = res["prepool_mlp"]  # 384-d pre-head pooled feature (chosen by main: better on speech+MR)
        CKPT.parent.mkdir(parents=True, exist_ok=True)
        torch.save({"kind": kind, "in_dim": 384, "hidden": 64, "state_dict": net.state_dict(),
                    "meta": {"backbone": MODEL.name, "val": m, "input": "prepool_384_input_of_model.head_8s_shingle"}}, CKPT)
    from live_caught.singing import load_singing_head
    h = load_singing_head(CKPT)
    pr = h(P[va])
    print("FINAL", json.dumps(metrics(pr, ty[va], y[va]), indent=1))


if __name__ == "__main__":
    main()
