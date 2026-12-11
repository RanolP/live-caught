"""Build the stage-1 tuning cache (src/live_caught/admin/tuning.py) for the LiveSingRangeEval dev VODs.  GPU.

  build_tuning_cache.py                       # every dev VOD without a cache
  build_tuning_cache.py --vids 32pXptSnnus    # just these
  build_tuning_cache.py --force               # rebuild existing caches

Computes what the production pipeline of scripts/build_demo_timelines_fast.py (--singing --emit-live, max_miss_streak=8)
feeds its tracker: per-step Stage-1 candidates and Stage-2 query signals for the 8/16/24 s windows, the singing p, and
the alignments.  All VODs go through the GPU in large batches (live_caught.gpu_batch); then one CPU process per VOD
runs the real tracker on the finished tables.  Tuning runs replay only the tracker.  Output: data/tuning_cache/<video_id>/ (local only, never committed); it also writes the
production timeline there (timeline.json) and reports whether its segments equal data/eval_timelines/<vid>.json.
"""
from __future__ import annotations

import argparse
import hashlib
import importlib.util
import json
import multiprocessing as mp
import os
import resource
import shutil
import sys
import time
from concurrent.futures import ProcessPoolExecutor, ThreadPoolExecutor
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
import live_caught.tracking as tracking  # noqa: E402
from live_caught import gpu_batch as GB  # noqa: E402
from live_caught.admin import tuning as TU  # noqa: E402
from live_caught.catalog import SongCatalog  # noqa: E402
from live_caught.dbbuild import model_id  # noqa: E402
from live_caught.frontend import LogFreqConfig, LogFreqFrontend  # noqa: E402
from live_caught.models import CQTResNetPrecision  # noqa: E402
from live_caught.pcm_cache import load_pcm_16k  # noqa: E402
from live_caught.singing import SingingHead  # noqa: E402
from live_caught.vectordb import ExternalVectorDB  # noqa: E402

_spec = importlib.util.spec_from_file_location("bdtf", ROOT / "scripts" / "build_demo_timelines_fast.py")
bdtf = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(bdtf)
RELEASE_MODEL = ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt"


# --------------------------------------------------------------------------- CPU workers: the real tracker, per VOD

_W: dict = {}  # db, cat, cfg, uuid_to_aids: filled before the pool forks, shared copy-on-write


def _limit_threads() -> None:
    torch.set_num_threads(1)


def write_signals(tmp: Path, q: dict[int, tuple[np.ndarray, np.ndarray]]) -> None:
    for c, (x, ln) in q.items():
        np.save(tmp / f"q{c}_len.npy", ln.astype(np.int32))
        for k, a, b in (("bass", 0, 12), ("dlnco", 12, 24), ("onset", 24, 28)):
            m = np.lib.format.open_memmap(tmp / f"q{c}_{k}.npy", "w+", np.float32, (*x.shape[:2], b - a))
            m[:] = x[..., a:b]


def finish_vod(vid: str, tmp: Path, out: Path, cands: dict, align: dict, meta: dict) -> dict:
    """Write the cache tables, run the tracker loop on them (TU.track_vod) and publish the directory."""
    t0, c0 = time.perf_counter(), time.process_time()
    np.savez(tmp / "cands.npz", **cands)
    np.savez(tmp / "align.npz", **align)
    meta = meta | {"version": TU.CACHE_VERSION, "n_align": len(align["i"]), "n_cands": len(cands["i"])}
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    vc = TU.VodCache(tmp)
    db = _W["db"]
    al = TU.ReplayAligner(vc.align, db)
    tracking.align_multisignal_fft = al.align
    loop = {}

    def before_finalize():
        loop["hits"], loop["misses"] = al.hits, al.misses
        al.enabled = False  # finalize uses the CPU aligner, as replay_vod does

    tl = TU.track_vod(vc.n, vc.get_q, vc.get_cands, db, _W["uuid_to_aids"], _W["cat"], _W["cfg"], before_finalize=before_finalize)
    for k, st in enumerate(tl["steps"]):
        st["p"] = round(float(vc.p[k]), 3)
    meta["cost"]["cpu_s"] = round(meta["cost"]["cpu_s"] + time.process_time() - c0, 1)
    ref = ROOT / "data" / "eval_timelines" / f"{vid}.json"
    if ref.exists():  # production cost of the stored timeline is the one the eval reports
        meta["cost"] = json.loads(ref.read_text(encoding="utf-8")).get("cost") or meta["cost"]
    timeline = {"video_id": vid, "duration_s": meta["duration_s"], "hop_s": TU.HOP_S, "model": meta["model"]} | tl | {"cost": meta["cost"]}
    (tmp / "timeline.json").write_text(json.dumps(timeline, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    if out.exists():
        shutil.rmtree(out)
    tmp.rename(out)
    return loop | {"segments": len(tl["segments"]), "wall_s": time.perf_counter() - t0}


# --------------------------------------------------------------------------- GPU side, all VODs in one batch


class Timer(dict):
    def __call__(self, name: str):
        timer = self

        class _T:
            def __enter__(self):
                self.t = time.perf_counter()

            def __exit__(self, *_):
                torch.cuda.synchronize()
                timer[name] = timer.get(name, 0.0) + time.perf_counter() - self.t

        return _T()


def load_input(audio: Path, cpu_fe: LogFreqFrontend | None):
    """PCM, decode mode and, with --cpu-frontend, the numpy log-CQT."""
    aud, mode = load_pcm_16k(audio)
    return aud, mode, (cpu_fe.log_cqt(aud, cmvn=False) if cpu_fe else None)


def build_all(vids: list[str], audio_dir: Path, out_dir: Path, env: dict, pool: ProcessPoolExecutor) -> None:
    t0, c0 = time.perf_counter(), time.process_time()
    torch.cuda.reset_peak_memory_stats()
    tm, idx, cfg = Timer(), env["idx"], env["cfg"]
    with tm("db_to_gpu"):
        s1 = GB.Stage1Index(idx, env["ref_hub"])
        bank = GB.RefBank(env["db"].get_stage2_track, int(idx.arrangement_ids.max()) + 1)
        fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
        head = SingingHead(env["head"]).net.cuda() if env["head"] else SingingHead().net.cuda()
    tmps = {}
    for v in vids:
        tmps[v] = out_dir / f"{v}.partial"
        if tmps[v].exists():
            shutil.rmtree(tmps[v])
        tmps[v].mkdir(parents=True)
    vods, acc, io = [], {c: [] for c in TU.CTX}, []
    ahead = 4 if env["cpu_frontend"] else 1
    # a bounded number of VODs is read ahead: the PCM of all VODs does not fit in memory
    with ThreadPoolExecutor(ahead) as rd, ThreadPoolExecutor(8) as wr:
        pend, rest = [], list(vids)
        while pend or rest:
            while rest and len(pend) < ahead + 1:
                pend.append((rest[0], rd.submit(load_input, audio_dir / f"{rest.pop(0)}.opus", fe if env["cpu_frontend"] else None)))
            v, fut = pend.pop(0)
            with tm("pcm_wait"):
                aud, mode, host_cqt = fut.result()
            audio_s = len(aud) / 16000
            with tm("pcm_upload"):
                x = torch.from_numpy(aud if host_cqt is None else host_cqt).cuda()
            with tm("cqt"):
                cqt = GB.log_cqt_gpu(fe, x) if host_cqt is None else x
            with tm("encode"):
                emb, p = GB.encode_gpu(env["model"], head, cqt if host_cqt is None else torch.from_numpy(host_cqt))
            del aud, fut, x, host_cqt
            n = len(emb)
            with tm("stage1"):
                rows = s1.rows(emb)
                cd = {c: s1.candidates(rows, M) for c, M in TU.CTX.items()}
            with tm("signals"):
                q = GB.query_signals(cqt, n, tuple(TU.CTX))
            with tm("signals_download"):
                host = {c: (a.cpu().numpy(), b.cpu().numpy()) for c, (a, b) in q.items()}
            np.save(tmps[v] / "p.npy", p.cpu().numpy().astype(np.float32))
            io.append(wr.submit(write_signals, tmps[v], host))
            for c in TU.CTX:
                acc[c].append((*q[c], *cd[c]))
            vods.append((v, n, mode, audio_s))
            del cqt, emb, rows, cd, q, host
        data, tables = {}, {}
        del s1.E, s1.hub  # Stage-1 is done; return its working blocks before the alignment allocates its own
        torch.cuda.empty_cache()
        for c in TU.CTX:
            data[c] = GB.CtxData(c, *(torch.cat(t) for t in zip(*acc.pop(c))))
        torch.cuda.empty_cache()
        with tm("align_candidates"):
            csr = env["csr"]
            for c in TU.CTX:
                tables[c] = GB.align_candidates(data[c], bank, *(torch.from_numpy(a).cuda() for a in csr), cfg.stage2_search_radius_s)
        n_cand_jobs = bank.stats["jobs"]
        spans, lo = [], 0
        for _, n, _, _ in vods:
            spans.append((lo, n))
            lo += n
        with tm("align_locked"):
            used, rounds = GB.resolve_active(data, tables, bank, spans, cfg, TU.HOP_S)
        with tm("tables"):
            host = {}
            for c, d in data.items():
                host[c] = {k: getattr(d, k).cpu().numpy() for k in ("sid", "aid", "off", "s1", "jq", "jaid", "jcoarse", "jres")}
        peak = torch.cuda.max_memory_allocated() / 2**20
        with tm("signals_write_wait"):
            for f in io:
                f.result()
        with tm("submit"):
            futs = {}
            names = np.array([idx.idx_to_canonical_id.get(s, "") for s in range(s1.S)])
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            tot = sum(n for _, n, _, _ in vods)
            for k, (v, n, mode, audio_s) in enumerate(vods):
                cands, align = vod_tables(k, *spans[k], host, used, names, cfg)
                gt = json.loads((TU.GT_DIR / f"{v}.json").read_text(encoding="utf-8"))
                cost = {"cpu_s": cpu * n / tot, "wall_s": round(wall * n / tot, 1), "peak_rss_mb": round(rss, 0),
                        "peak_gpu_mb": round(peak, 0), "audio_s": round(audio_s, 1)}  # share of the batch by steps
                meta = {"video_id": v, "duration_s": gt["duration_s"], "model": env["model_name"], "db_sha256": env["db_sha"],
                        "works_sha256": env["works_sha"], "uuid_to_aids": env["uuid_to_aids"], "config": TU.dataclasses.asdict(cfg),
                        "cost": cost, "build_wall_s": cost["wall_s"], "decode": mode, "built": TU._now(), "n": n}
                futs[v] = pool.submit(finish_vod, v, tmps[v], out_dir / v, cands, align, meta)
        with tm("tracker_workers"):
            for v, f in futs.items():
                r = f.result()
                print(f"  {v}: {r['segments']} segments, tracker {r['wall_s']:.1f}s, lookups {r['hits']}, CPU alignments in the loop {r['misses']}", flush=True)
    print(f"{len(vods)} VODs, {tot} steps in {time.perf_counter() - t0:.1f}s (+ {env['setup_s']:.1f}s setup); "
          f"{n_cand_jobs} candidate + {bank.stats['jobs'] - n_cand_jobs} locked-song alignments in {bank.stats['batches']} batches, "
          f"{rounds} rounds; peak VRAM {peak:.0f} MiB allocated, {torch.cuda.max_memory_reserved() / 2**20:.0f} reserved")
    print("  " + ", ".join(f"{k} {v:.2f}" for k, v in tm.items()), flush=True)


def vod_tables(k: int, lo: int, n: int, host: dict, used: dict, names: np.ndarray, cfg) -> tuple[dict, dict]:
    """cands.npz and align.npz columns of one VOD (TU.VodCache format)."""
    cd, al = [], []
    for c, h in host.items():
        sid = h["sid"][lo : lo + n]
        i, j = np.nonzero(sid >= 0)
        cd.append((i, np.full(len(i), c), sid[i, j], h["aid"][lo + i, j], h["off"][lo + i, j], h["s1"][lo + i, j]))
        a, b = np.searchsorted(h["jq"], [lo, lo + n])
        al.append((h["jq"][a:b] - lo, np.full(b - a, c), h["jaid"][a:b], h["jcoarse"][a:b],
                   np.full(b - a, cfg.stage2_search_radius_s), h["jres"][a:b]))
        u = used[(k, c)]
        if u:
            al.append((np.array([x[0] for x in u]), np.full(len(u), c), np.array([x[1] for x in u]), np.array([x[2] for x in u]),
                       np.full(len(u), cfg.slope1_search_radius_s), np.array([x[3] for x in u])))
    i, c, sid, aid, off, s1 = (np.concatenate(x) for x in zip(*cd))
    uu, ui = np.unique(names[sid], return_inverse=True)
    cands = {"uuids": uu, "i": i.astype(np.int32), "c": c.astype(np.int8), "u": ui.astype(np.int32), "aid": aid.astype(np.int32),
             "off": off.astype(np.float64), "s1": s1.astype(np.float64)}
    i, c, aid, co, rad, r = (np.concatenate(x) for x in zip(*al))
    align = {"i": i.astype(np.int32), "c": c.astype(np.int8), "aid": aid.astype(np.int32), "coarse": co, "radius": rad,
             "score": np.stack([r[:, 1], r[:, 0], r[:, 2] / GB.QFPS], 1), "semi": r[:, 3].astype(np.int8), "corr": r[:, 4:7]}
    return cands, align


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", nargs="*", help="default: every dev VOD in eval/live_sing_range")
    ap.add_argument("--audio-dir", type=Path, default=ROOT / "data" / "demo_vods")
    ap.add_argument("--out", type=Path, default=TU.CACHE_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", type=Path, default=RELEASE_MODEL, help="must be the model the DB was embedded with")
    ap.add_argument("--head", type=Path, default=None, help="singing head trained on --model's features; required with another model")
    ap.add_argument("--cpu-frontend", action="store_true",
                    help="numpy CQT and CPU CMVN: slower, closer to build_demo_timelines_fast.py (not bit-identical)")
    a = ap.parse_args()
    if a.model != RELEASE_MODEL and a.head is None:
        ap.error("--model needs its own --head: a singing head only fits the backbone it was trained on")
    dev = {g["video_id"] for g in TU.dev_gt("dev")}
    vids = a.vids or sorted(dev)
    bad = [v for v in vids if v not in dev]
    if bad:
        raise SystemExit(f"not dev VODs (tuning never touches test): {bad}")
    todo = [v for v in vids if a.force or not (a.out / v / "meta.json").exists()]
    print(f"{len(todo)} VODs to cache: {todo}", flush=True)
    if not todo:
        return
    t0 = time.perf_counter()
    missing = [v for v in todo if not (a.audio_dir / f"{v}.opus").exists()]
    for v in missing:
        print(f"{v}: no audio at {a.audio_dir / f'{v}.opus'}, skipped", flush=True)
    todo = [v for v in todo if v not in missing]
    if not todo:
        return
    db_sha = TU.sha256_file(TU.DB_PATH)
    if TU.DB_PATH == TU.RELEASE_DB_PATH and db_sha != bdtf.RELEASE_DB_SHA256:
        raise SystemExit(f"{TU.DB_PATH} sha256 {db_sha} != release {bdtf.RELEASE_DB_SHA256}")
    cat = SongCatalog.load(TU.WORKS_PATH)
    db0 = ExternalVectorDB.load(TU.DB_PATH)
    if TU.DB_PATH != TU.RELEASE_DB_PATH and db0.model_id != model_id(a.model):
        raise SystemExit(f"{TU.DB_PATH} was embedded with {db0.model_id}, not {a.model} ({model_id(a.model)})")
    idx = db0.to_shingle_index(cat)
    E = idx.embeddings
    uuid_to_aids: dict[str, list[int]] = {}
    for s, ar in set(zip(idx.song_ids.tolist(), idx.arrangement_ids.tolist())):
        uuid_to_aids.setdefault(idx.idx_to_canonical_id[s], []).append(ar)
    per_sid = [uuid_to_aids.get(idx.idx_to_canonical_id.get(s), []) for s in range(int(idx.song_ids.max()) + 1)]
    cnt = np.array([len(x) for x in per_sid], np.int64)
    csr = (np.cumsum(cnt) - cnt, cnt, np.array([x for y in per_sid for x in y], np.int64))
    cfg, tdb = TU.base_config(), TU.TrackDB(db0)
    for ar in range(int(idx.arrangement_ids.max()) + 1):
        tdb.get_stage2_track(ar)
    _W.update(db=tdb, cat=cat, cfg=cfg, uuid_to_aids=uuid_to_aids)
    # Fork before CUDA starts: the workers run the CPU tracker and share the DB copy-on-write.
    pool = ProcessPoolExecutor(min(len(todo), os.cpu_count() or 1), mp_context=mp.get_context("fork"), initializer=_limit_threads)
    pool.submit(int).result()
    with pool:
        # WSL pages VRAM overflow to RAM (10x slower) without an error; with a cap it raises instead.
        free, total = torch.cuda.mem_get_info()
        cap = min(0.82, (free - (256 << 20)) / total)
        torch.cuda.set_per_process_memory_fraction(cap)
        print(f"VRAM {free >> 20} of {total >> 20} MiB free, capped at {cap * total / 2**20:.0f} MiB", flush=True)
        sd = torch.load(a.model, map_location="cuda", weights_only=True)
        model = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).cuda().eval()
        model.load_state_dict(sd)
        rng = np.random.default_rng(0)
        sub = torch.from_numpy(E[rng.choice(len(E), 2000, replace=False)]).cuda()
        Eg = torch.from_numpy(E).cuda()
        ref_hub = np.concatenate(
            [torch.topk(Eg[i : i + 16384] @ sub.T, k=20, dim=1).values.mean(dim=1).cpu().numpy() for i in range(0, len(E), 16384)]
        )
        del Eg, sub
        env = {"model": model, "model_name": a.model.stem, "head": a.head, "idx": idx, "ref_hub": ref_hub, "db": tdb, "cfg": cfg,
               "uuid_to_aids": uuid_to_aids, "csr": csr, "cpu_frontend": a.cpu_frontend, "db_sha": db_sha, "setup_s": time.perf_counter() - t0,
               "works_sha": hashlib.sha256(TU.WORKS_PATH.read_bytes()).hexdigest()}
        build_all(todo, a.audio_dir, a.out, env, pool)


if __name__ == "__main__":
    main()
