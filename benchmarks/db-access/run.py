"""How many DB bytes does the HTTP client read per 2 s step of a stream, and how long does the lookup take?

Replays whole VODs in stream order through HttpVectorDB: every 2 s step searches Stage 1 with the 8, 16 and 24 s
contexts and fetches the Stage-2 blobs of their candidates. The client's caches persist across steps, as in a live session.
The tracker skips some of these lookups, so the figures are an upper bound for one stream.
"""

from __future__ import annotations

import argparse
import json
import time
from pathlib import Path

import numpy as np
import onnxruntime as ort

from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.httpdb import HttpVectorDB
from live_caught.pcm_cache import load_pcm_16k
from live_caught.stream_replay import CTX, HOP_S

FPS, WIN_F = 25, 200
SETTINGS = {  # name -> keep_reads, nprobe
    "keep_reads": (True, 2), "no_keep_reads": (False, 2), "keep_reads_nprobe8": (True, 8), "keep_reads_nprobe16": (True, 16),
}


def embed(audio: Path, onnx: Path, threads: int) -> np.ndarray:
    """Embedding of the 8 s window at every 2 s step, CMVN per window."""
    pcm, _ = load_pcm_16k(audio, None)
    cqt = LogFreqFrontend(LogFreqConfig(bins_per_octave=24)).log_cqt(pcm, cmvn=False)
    so = ort.SessionOptions()
    so.intra_op_num_threads = threads
    so.log_severity_level = 3
    sess = ort.InferenceSession(str(onnx), so, providers=["CPUExecutionProvider"])
    hop = int(HOP_S * FPS)
    starts = range(0, cqt.shape[1] - WIN_F + 1, hop)
    out = []
    for i in range(0, len(starts), 32):
        x = np.stack([cqt[:, s : s + WIN_F] for s in starts[i : i + 32]]).astype(np.float32)
        x = (x - x.mean((1, 2), keepdims=True)) / (x.std((1, 2), keepdims=True) + 1e-4)  # as gpu_batch.encode_gpu
        out.append(sess.run(["embedding"], {"cqt": x[:, None]})[0])
    return np.concatenate(out)


def replay(db_dir: str, emb: np.ndarray, keep_reads: bool, nprobe: int = 2) -> dict:
    db = HttpVectorDB(db_dir, keep_reads=keep_reads)
    st = db.transport_stats()
    open_bytes, open_requests = st.bytes_read, st.range_requests
    rows = []  # per step: stage-1 bytes, stage-2 bytes, requests, stage-1 ms, stage-2 ms
    for i in range(len(emb)):
        s1b = s2b = 0
        s1t = s2t = 0.0
        r0 = st.range_requests
        for k in CTX.values():
            q = emb[i : i + k]
            b, t = st.bytes_read, time.perf_counter()
            cands = db.search_stage1(q, np.arange(len(q)) * HOP_S, nprobe=nprobe)
            t1, b1 = time.perf_counter(), st.bytes_read
            for c in cands:
                db.fetch_song(c.song_idx)
            s1b, s1t = s1b + b1 - b, s1t + t1 - t
            s2b, s2t = s2b + st.bytes_read - b1, s2t + time.perf_counter() - t1
        rows.append((s1b, s2b, st.range_requests - r0, s1t * 1e3, s2t * 1e3))
    a = np.array(rows, float)
    kb = a[:, :2].sum(1) / 1e3
    mins = len(a) * HOP_S / 60
    n10 = int(600 / HOP_S)
    n30 = 3 * n10
    return {
        "steps": len(a), "db_total_mb": round(db.manifest["stats"]["total_bytes"] / 1e6, 2),
        "open_kb": round(open_bytes / 1e3, 1),
        "kb_per_step": {"mean": round(kb.mean(), 1), "median": round(float(np.median(kb)), 1), "p95": round(float(np.percentile(kb, 95)), 1)},
        "stage1_kb_per_step": round(a[:, 0].mean() / 1e3, 1), "stage2_kb_per_step": round(a[:, 1].mean() / 1e3, 1),
        "requests_per_step": round(a[:, 2].mean(), 2),
        "mb_per_minute": round(kb.sum() / 1e3 / mins, 2), "mb_total": round(kb.sum() / 1e3, 1),
        "lookup_ms_per_step": {"mean": round(a[:, 3:].sum(1).mean(), 1), "p95": round(float(np.percentile(a[:, 3:].sum(1), 95)), 1)},
        "mb_per_minute_by_10min": [round(kb[j : j + n10].sum() / 1e3 / (len(kb[j : j + n10]) * HOP_S / 60), 2) for j in range(0, len(kb), n10)],
        "first_30min": {"mb": round(open_bytes / 1e6 + kb[:n30].sum() / 1e3, 1), "requests": open_requests + int(a[:n30, 2].sum())},  # opening included
        "cache_hit_rate": round(st.cache_hits / max(1, st.cache_hits + st.cache_misses), 3),
        "resident_mb": round(db.memory_bytes()["total_resident_bytes"] / 1e6, 2),
    }


def recall(db_dir: str, npz: Path, works: Path, emb: np.ndarray, labels: list, every: int = 3) -> dict:
    """Is the labelled song first, and among the candidates, inside its labelled range? Exact index against HTTP client."""
    from live_caught.catalog import SongCatalog
    from live_caught.retrieval import get_stage1_top_candidates
    from live_caught.vectordb import ExternalVectorDB

    idx = ExternalVectorDB.load(npz).to_shingle_index(SongCatalog.load(works))
    ids = set(idx.idx_to_canonical_id.values())
    E = idx.embeddings
    # CSLS hubness of each reference against a fixed random cohort of references
    coh = E[np.random.default_rng(0).choice(len(E), 2000, replace=False)]
    hub = np.concatenate([np.partition(E[i : i + 8192] @ coh.T, -20, axis=1)[:, -20:].mean(1) for i in range(0, len(E), 8192)])
    db = HttpVectorDB(db_dir)
    out = {}
    for ctx, k in CTX.items():
        hits: dict[str, list] = {}
        n = 0
        for r in labels:
            if r["label"] not in ids:
                continue
            for i in range(int(np.ceil(r["start_s"] / HOP_S)), int((r["end_s"] - ctx) // HOP_S) + 1, every):
                q = emb[i : i + k]
                if len(q) < k:
                    continue
                n += 1
                off = np.arange(k) * HOP_S
                got = {"exact": [(c[0], c[3]) for c in get_stage1_top_candidates(idx, hub, q, off)]}
                for p in (2, 8, 16):
                    got[f"http_nprobe{p}"] = [(db.fetch_song(c.song_idx).work.id, c.raw_score) for c in db.search_stage1(q, off, nprobe=p)]
                for name, cs in got.items():
                    hits.setdefault(name, []).append((max(cs, key=lambda c: c[1])[0] == r["label"], r["label"] in {c[0] for c in cs}))
        out[f"{ctx}s"] = {"windows": n} | {m: {"first": round(float(np.mean([h[0] for h in v])), 3), "in_candidates": round(float(np.mean([h[1] for h in v])), 3)} for m, v in hits.items()}
    return out


def probe(url: str, n: int = 40) -> dict:
    """Round-trip time of single Range reads of one song's Stage-2 blob from the deployed DB."""
    db = HttpVectorDB(url)
    ms = []
    for i in np.random.default_rng(0).choice(db.manifest["stats"]["songs"], n, replace=False):
        db._lookup_s2_dir(int(i))
        t = time.perf_counter()
        db.fetch_song(int(i))
        ms.append((time.perf_counter() - t) * 1e3)
    return {"url": url, "reads": n, "median_ms": round(float(np.median(ms)), 1), "p95_ms": round(float(np.percentile(ms, 95)), 1)}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("audio", type=Path, nargs="+")
    ap.add_argument("--onnx", type=Path, required=True)
    ap.add_argument("--db", required=True, help="directory written by scripts/export_http_db.py")
    ap.add_argument("--exact", type=Path, nargs=2, metavar=("NPZ", "WORKS"), help="also compare with the exact in-memory index")
    ap.add_argument("--probe-url", help="also time Range reads from a deployed DB")
    ap.add_argument("--timelines", type=Path, default=Path("web/public/timelines"), help="hand labels for --exact")
    ap.add_argument("--settings", nargs="+", choices=list(SETTINGS), default=list(SETTINGS), help="which client settings to replay")
    ap.add_argument("--threads", type=int, default=4)
    ap.add_argument("--emb-cache", type=Path, default=Path("artifacts/benchmarks/db-access"))
    ap.add_argument("--out", type=Path)
    a = ap.parse_args()
    a.emb_cache.mkdir(parents=True, exist_ok=True)
    res = {}
    for f in a.audio:
        c = a.emb_cache / f"{f.name.split('.')[0]}-{a.onnx.stem}.npy"
        if not c.exists():
            np.save(c, embed(f, a.onnx, a.threads))
        emb = np.load(c)
        vid = f.name.split(".")[0]
        r = res[vid] = {s: replay(a.db, emb, *SETTINGS[s]) for s in a.settings}
        if a.exact:
            labels = json.loads((a.timelines / f"{vid}.json").read_text(encoding="utf-8"))["hand"]
            r["labelled_song_recall"] = recall(a.db, *a.exact, emb, labels)
    if a.probe_url:
        res["network"] = probe(a.probe_url)
    print(json.dumps(res, indent=1))
    if a.out:
        a.out.write_text(json.dumps(res, indent=1) + "\n")


if __name__ == "__main__":
    main()
