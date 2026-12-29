#!/usr/bin/env python3
"""DB build pipeline (docs/db-build.md): prepare -> embed -> compile (+ verify, export).

  scripts/build_db.py all --model artifacts/release/cqt_resnet_p_db_only_8s_v0.8.0.pt
  scripts/build_db.py prepare [--jobs 3]
  scripts/build_db.py embed   --model X.pt
  scripts/build_db.py compile --model X.pt   -> artifacts/build/<model_id>/db.lcvdb.npz (+ site/ via export_http_db)
  scripts/build_db.py verify  --model X.pt   self-retrieval top-1 on the compiled DB
  scripts/build_db.py check-model --model Y.pt   loading the compiled DB with another model id must fail
`LIMIT = N` takes the first N catalog sources (deterministic) for smoke runs.
"""
from __future__ import annotations

import argparse
import json
import multiprocessing as mp
import os
import shutil
import subprocess
import sys
import time
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught import dbbuild as B  # noqa: E402

WORKS = ROOT / "catalog" / "works.jsonl"
DATA = B.DATA
STAGE1_SCALE = ROOT / "configs" / "stage1_scale.json"  # {model_id: [scale, offset]}, from scripts/calibrate_stage1.py
DEFAULT_MODEL = ROOT / "artifacts" / "release" / "cqt_resnet_p_db_only_8s_v0.8.0.pt"
WORKERS = 12
GPU_GB = 3.0
SEED_DIR = None
LIMIT = None
VERIFY_N = 300
YTDLP = ["uvx", "--from", "yt-dlp[default]", "yt-dlp", "--js-runtimes", "node"]
RATE_MARKERS = ("429", "Too Many Requests", "not a bot",  # not "confirm you": it also matches the per-video "confirm your age"
 "rate-limit", "rate limit")
# per-video dead ends: they say nothing about the downloader's health, so the failure-rate abort skips them
DEAD_MARKERS = ("Private video", "confirm your age", "Video unavailable", "has been removed", "not available in your country")


def gate() -> None:
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "check_catalog.py")], capture_output=True, text=True)
    if r.returncode != 0:
        sys.exit("check_catalog.py failed:\n" + r.stdout + r.stderr)


def sources(limit: int | None) -> dict[str, str]:
    src, bad = B.catalog_sources(WORKS)
    if bad:
        print(f"WARN {len(bad)} source URLs have no recognisable video id (skipped): {bad[:3]}", flush=True)
    items = sorted(src.items())
    return dict(items[:limit]) if limit else dict(items)


# ---------------- prepare ----------------
def download_one(key: str, url: str, timeout: int = 300) -> tuple[str, str | None]:
    out = B.opus_path(key, DATA)
    out.parent.mkdir(parents=True, exist_ok=True)
    tmpl = str(out.parent / f"{B.key_file(key)}.%(ext)s")
    cmd = YTDLP + ["--no-playlist", "--quiet", "--no-warnings", "-f", "bestaudio[ext=webm]/bestaudio/best",
                   "-x", "--audio-format", "opus", "--audio-quality", "64K", "-o", tmpl, url]
    try:
        r = subprocess.run(cmd, capture_output=True, text=True, timeout=timeout)
    except subprocess.TimeoutExpired:
        return key, "timeout"
    if r.returncode != 0 or not out.exists() or out.stat().st_size < 10_000:
        err = (r.stderr or r.stdout or "unknown").strip().splitlines()
        out.unlink(missing_ok=True)
        return key, (err[-1] if err else "unknown")[:300]
    return key, None


def cmd_prepare(a) -> dict:
    src = sources(LIMIT)
    seeded = 0
    if SEED_DIR:
        for key in src:
            if key.startswith("yt:"):
                s = Path(SEED_DIR) / f"{key[3:]}.opus"
                d = B.opus_path(key, DATA)
                if s.exists() and not d.exists():
                    d.parent.mkdir(parents=True, exist_ok=True)
                    shutil.copy2(s, d)
                    seeded += 1
    todo = {k: u for k, u in src.items() if not B.opus_path(k, DATA).exists()}
    print(f"prepare: {len(src)} sources, {seeded} seeded, {len(src) - len(todo) - seeded} cached, {len(todo)} to download "
          f"(jobs={a.jobs})", flush=True)
    t0 = time.perf_counter()
    fails: dict[str, str] = {}
    done = 0
    with ThreadPoolExecutor(a.jobs) as ex:
        futs = [ex.submit(download_one, k, u) for k, u in todo.items()]
        try:
            for f in as_completed(futs):
                k, err = f.result()
                done += 1
                if err:
                    fails[k] = err
                    print(f"  FAIL {k} {todo[k]} :: {err}", flush=True)
                    if any(m in err for m in RATE_MARKERS):
                        for g in futs:
                            g.cancel()
                        sys.exit(f"ABORT: possible YouTube rate limiting/blocking: {err}")
                if done % 25 == 0:
                    print(f"  [{done}/{len(todo)}] fail {len(fails)} {time.perf_counter()-t0:.0f}s", flush=True)
                live_fails = sum(not any(m in e for m in DEAD_MARKERS) for e in fails.values())
                if done >= 40 and live_fails / done > 0.05:
                    for g in futs:
                        g.cancel()
                    sys.exit(f"ABORT: failure rate {live_fails}/{done} above 5% (dead videos excluded)")
        except KeyboardInterrupt:
            for g in futs:
                g.cancel()
            raise
    wall = time.perf_counter() - t0
    sizes = [B.opus_path(k, DATA).stat().st_size for k in src if B.opus_path(k, DATA).exists()]
    fp = DATA / "opus" / "failures.jsonl"
    fp.parent.mkdir(parents=True, exist_ok=True)
    fp.write_text("".join(json.dumps({"source": k, "url": src[k], "error": e}) + "\n" for k, e in fails.items()))
    print(f"prepare done: downloaded {len(todo)-len(fails)} fail {len(fails)} wall {wall:.1f}s; "
          f"opus {len(sizes)} files, mean {np.mean(sizes)/2**20 if sizes else 0:.2f} MB, total {sum(sizes)/2**30:.2f} GB", flush=True)
    return {"wall": wall, "downloaded": len(todo) - len(fails), "failed": len(fails)}


# ---------------- embed ----------------
def cmd_embed(a) -> dict:
    src = sources(LIMIT)
    mid, dsp, lv = B.model_id(a.model), B.dsp_version(), B.levels_version()
    have_opus = [k for k in src if B.opus_path(k, DATA).exists()]
    miss_opus = len(src) - len(have_opus)
    need_emb = {k for k in have_opus if not B.emb_path(mid, k, DATA).exists()}
    need_s2 = {k for k in have_opus if not B.s2_path(dsp, k, DATA).exists()}
    need_lv = {k for k in have_opus if not B.levels_path(lv, k, DATA).exists()}
    todo = sorted(need_emb | need_s2 | need_lv)
    print(f"embed: model {mid} dsp {dsp}; {len(have_opus)} sources with opus ({miss_opus} without); "
          f"{len(need_emb)} new (source, model) pairs, {len(need_s2)} new (source, dsp) pairs, {len(need_lv)} new level rows", flush=True)
    if not todo:
        print("embed: 0 new pairs, 0 GPU work", flush=True)
        return {"wall": 0.0, "new_pairs": 0, "gpu_peak_gb": 0.0}
    import torch

    from live_caught.frontend import LogFreqConfig, LogFreqFrontend

    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=B.BPO))
    model = B.load_model(a.model, GPU_GB) if need_emb else None
    os.environ.setdefault("OMP_NUM_THREADS", "1")
    os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
    ctx = mp.get_context("forkserver")
    t0 = time.perf_counter()
    t_gpu = 0.0
    errors: dict[str, str] = {}
    n_done = 0
    it = iter(todo)
    with ctx.Pool(WORKERS, initializer=B._init_worker) as pool:
        jobs = ((k, str(B.opus_path(k, DATA)), k in need_s2, k in need_lv) for k in todo)
        for key, cqt, s2, levels, err in pool.imap_unordered(B.worker_job, jobs, chunksize=1):
            n_done += 1
            if err:
                errors[key] = err
                print(f"  ERR {key}: {err}", flush=True)
                continue
            if s2 is not None:
                B.save_s2(B.s2_path(dsp, key, DATA), s2)
            if levels is not None:
                B.save_s2(B.levels_path(lv, key, DATA), levels)
            if key in need_emb:
                g0 = time.perf_counter()
                vecs, offs = B.encode_cqt(model, fe, cqt)
                B.save_emb(B.emb_path(mid, key, DATA), key, mid, vecs, offs)
                t_gpu += time.perf_counter() - g0
            if n_done % 100 == 0:
                print(f"  [{n_done}/{len(todo)}] {time.perf_counter()-t0:.0f}s gpu_time {t_gpu:.0f}s", flush=True)
    wall = time.perf_counter() - t0
    peak = torch.cuda.max_memory_allocated() / 2**30 if model is not None else 0.0
    print(f"embed done: {len(todo)-len(errors)} ok, {len(errors)} err, wall {wall:.1f}s "
          f"({wall/max(len(todo),1)*1000:.0f} ms/source), gpu busy {t_gpu:.1f}s, gpu peak alloc {peak:.2f} GB", flush=True)
    return {"wall": wall, "new_pairs": len(need_emb), "gpu_peak_gb": peak, "errors": errors, "per_source_s": wall / max(len(todo), 1)}


# ---------------- compile ----------------
def build_dir(mid: str) -> Path:
    return ROOT / "artifacts" / "build" / mid


def cmd_compile(a) -> dict:
    from live_caught.vectordb import ExternalVectorDB

    mid, dsp, lv = B.model_id(a.model), B.dsp_version(), B.levels_version()
    t0 = time.perf_counter()
    s1_scale, s1_offset = json.loads(STAGE1_SCALE.read_text()).get(mid, (1.0, 0.0))
    db = ExternalVectorDB(embed_dim=B.EMBED_DIM, model_id=mid, dsp_version=dsp, s1_scale=s1_scale, s1_offset=s1_offset)
    n_works = n_src = missing = 0
    for line in WORKS.read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        w = json.loads(line)
        added = False
        for label, url in sorted((w.get("sources") or {}).items()):
            k = B.source_key(url)
            ep = B.emb_path(mid, k, DATA) if k else None
            if ep is None or not ep.exists():
                missing += 1
                continue
            vecs, offs = B.load_emb(ep, mid)
            sp = B.s2_path(dsp, k, DATA)
            s2 = None
            if sp.exists():
                from live_caught.vectordb import unpack_multisignal_int8

                s2 = unpack_multisignal_int8(np.load(sp))
            lp = B.levels_path(lv, k, DATA)
            db.add_song(w["id"], vecs, offs, stage2_track=s2, level_rows=np.load(lp) if lp.exists() else None)
            n_src += 1
            added = True
        n_works += added
    out = build_dir(mid)
    out.mkdir(parents=True, exist_ok=True)
    npz = out / "db.lcvdb.npz"
    size = db.save(npz)
    t_npz = time.perf_counter() - t0
    (out / "build.json").write_text(json.dumps({"model_id": mid, "dsp_version": dsp, "model": str(a.model),
                                                 "works": n_works, "sources": n_src, "missing_sources": missing}, indent=1))
    print(f"compile: {n_works} works, {n_src} sources, {missing} catalog sources without embeddings; "
          f"npz {size/2**20:.1f} MB in {t_npz:.1f}s -> {npz}", flush=True)
    t1 = time.perf_counter()
    site = out / "site"
    r = subprocess.run([sys.executable, str(ROOT / "scripts" / "export_http_db.py"), "--input", str(npz), "--output-dir", str(site),
                        "--version", mid, "--verify"], capture_output=True, text=True, env={**os.environ, "PYTHONPATH": str(ROOT / "src")})
    t_http = time.perf_counter() - t1
    print(r.stdout[-1500:], flush=True)
    if r.returncode != 0:
        print(r.stderr[-1500:])
        sys.exit("export_http_db --verify FAILED")
    print(f"compile: http db in {t_http:.1f}s -> {site}", flush=True)
    return {"npz_s": t_npz, "http_s": t_http, "npz": str(npz)}


# ---------------- verify / check-model ----------------
def cmd_verify(a) -> dict:
    import torch

    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    from live_caught.vectordb import ExternalVectorDB, dequantize_unit_int8

    mid = B.model_id(a.model)
    db = ExternalVectorDB.load(build_dir(mid) / "db.lcvdb.npz", expect_model_id=mid)
    Q = torch.from_numpy(dequantize_unit_int8(np.concatenate(db._q_embs))).cuda()
    S = np.concatenate(db._row_sids)
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=B.BPO))
    model = B.load_model(a.model, GPU_GB)
    src = sources(None)
    keys = [k for k in sorted(src) if B.opus_path(k, DATA).exists() and B.emb_path(mid, k, DATA).exists()]
    if VERIFY_N:
        rng = np.random.default_rng(0)
        keys = sorted(rng.choice(keys, min(VERIFY_N, len(keys)), replace=False).tolist())
    k2work = {}
    for line in WORKS.read_text(encoding="utf-8").splitlines():
        if line.strip():
            w = json.loads(line)
            for u in (w.get("sources") or {}).values():
                if (kk := B.source_key(u)):
                    k2work.setdefault(kk, w["id"])
    hit_al = hit_sh = n = 0
    misses = []
    for k in keys:
        wid = k2work[k]
        if wid not in db._sid_to_idx:
            continue
        cqt = B.cqt_from_opus(B.opus_path(k, DATA), fe)
        e, _ = B.encode_cqt(model, fe, cqt)
        e2, _ = B.encode_cqt(model, fe, cqt[:, 25:])  # 1 s off the 2 s hop grid
        mid_i = len(e) // 2
        ok = []
        for q in (e[mid_i], e2[min(mid_i, len(e2) - 1)]):
            qv = torch.nn.functional.normalize(torch.from_numpy(q[None]).cuda(), dim=1)
            ok.append(int(S[int((qv @ Q.T).argmax())]) == db._sid_to_idx[wid])
        hit_al += ok[0]
        hit_sh += ok[1]
        n += 1
        if not ok[1]:
            misses.append(k)
    res = {"sources_eval": n, "top1_grid_aligned": hit_al / max(n, 1), "top1_1s_shifted": hit_sh / max(n, 1), "misses_shifted": misses[:20]}
    print("verify:", json.dumps(res), flush=True)
    return res


def cmd_check_model(a) -> dict:
    from live_caught.vectordb import ExternalVectorDB

    mid_ok = B.model_id(DEFAULT_MODEL)
    other = B.model_id(a.model)
    npz = build_dir(mid_ok) / "db.lcvdb.npz"
    ExternalVectorDB.load(npz, expect_model_id=mid_ok)
    print(f"load with matching model id {mid_ok}: ok")
    try:
        ExternalVectorDB.load(npz, expect_model_id=other)
    except ValueError as e:
        print(f"load with mismatched model id {other}: FAILED as required: {e}")
        return {"mismatch_fails": True}
    sys.exit("BUG: DB loaded with a different model id")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("step", choices=["prepare", "embed", "compile", "verify", "check-model", "all"])
    ap.add_argument("--model", type=Path, default=DEFAULT_MODEL)
    ap.add_argument("--jobs", type=int, default=3, help="concurrent downloads")
    a = ap.parse_args()
    if a.step in ("prepare", "all"):
        gate()
        cmd_prepare(a)
    if a.step in ("embed", "all"):
        cmd_embed(a)
    if a.step in ("compile", "all"):
        cmd_compile(a)
    if a.step == "verify":
        cmd_verify(a)
    if a.step == "check-model":
        cmd_check_model(a)


if __name__ == "__main__":
    main()
