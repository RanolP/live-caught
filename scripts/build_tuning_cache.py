"""Build the stage-1 tuning cache (src/live_caught/admin/tuning.py) for the LiveSingRangeEval dev VODs.  GPU.

  build_tuning_cache.py                       # every dev VOD without a cache
  build_tuning_cache.py --vids 32pXptSnnus    # just these
  build_tuning_cache.py --force               # rebuild existing caches

Computes what the production pipeline of scripts/build_demo_timelines_fast.py (--singing --emit-live, max_miss_streak=8)
feeds its tracker: per-step Stage-1 candidates and Stage-2 query signals for the 8/16/24 s windows, the singing p, and
the alignments.  All VODs go through the GPU in large batches (gpu_batch.prepare_vod / align_vods, the code the release
build runs per VOD); then one CPU process per VOD runs the real tracker on the finished tables (stream_replay.replay).  Tuning runs replay only the tracker.  Output: data/tuning_cache/<video_id>/ (local only, never committed); it also writes the
production timeline there (timeline.json) and reports whether its segments equal data/eval_timelines/<vid>.json.
"""
from __future__ import annotations

import argparse
import hashlib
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
from live_caught import gpu_batch as GB  # noqa: E402
from live_caught.admin import tuning as TU  # noqa: E402
from live_caught.catalog import SongCatalog  # noqa: E402
from live_caught.dbbuild import model_id  # noqa: E402
from live_caught.frontend import LogFreqConfig, LogFreqFrontend  # noqa: E402
from live_caught.pcm_cache import load_pcm_16k  # noqa: E402
from live_caught.singing import SingingHead  # noqa: E402
from live_caught.stream_replay import replay  # noqa: E402
from live_caught.vectordb import ExternalVectorDB  # noqa: E402

sys.path.insert(0, str(ROOT / "scripts"))
from build_demo_timelines_fast import RELEASE_DB_SHA256, RELEASE_MODEL, load_model  # noqa: E402

AUDIO_DIR = ROOT / "data" / "demo_vods"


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
    """Write the cache tables, run the tracker on them (stream_replay.replay) and publish the directory."""
    t0, c0 = time.perf_counter(), time.process_time()
    np.savez(tmp / "cands.npz", **cands)
    np.savez(tmp / "align.npz", **align)
    meta = meta | {"version": TU.CACHE_VERSION, "n_align": len(align["i"]), "n_cands": len(cands["i"])}
    (tmp / "meta.json").write_text(json.dumps(meta, ensure_ascii=False), encoding="utf-8")
    vc = TU.VodCache(tmp)
    tl, loop = replay(vc, _W["db"], _W["uuid_to_aids"], _W["cat"], _W["cfg"])
    tl.pop("observations")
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


def load_input(audio: Path, fe: LogFreqFrontend):
    """Audio length, decode mode and the numpy log-CQT (the CPU frontend, as the release build)."""
    aud, mode = load_pcm_16k(audio)
    return len(aud) / 16000, mode, fe.log_cqt(aud, cmvn=False)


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
    vods, prepared, io = [], [], []
    ahead = 4
    # a bounded number of VODs is read ahead: the CQT of all VODs does not fit in memory
    with ThreadPoolExecutor(ahead) as rd, ThreadPoolExecutor(8) as wr:
        pend, rest = [], list(vids)
        while pend or rest:
            while rest and len(pend) < ahead + 1:
                pend.append((rest[0], rd.submit(load_input, audio_dir / f"{rest.pop(0)}.opus", fe)))
            v, fut = pend.pop(0)
            with tm("pcm_cqt_wait"):
                audio_s, mode, host_cqt = fut.result()
            with tm("cqt_upload"):
                cqt_cpu = torch.from_numpy(host_cqt)
                cqt = cqt_cpu.cuda()
            with tm("encode"):  # CMVN on the CPU copy, as the release build
                emb, p = GB.encode_gpu(env["model"], head, cqt_cpu)
            del fut, host_cqt, cqt_cpu
            n = len(emb)
            with tm("stage1_signals"):
                vod = GB.prepare_vod(s1, cqt, emb, TU.CTX)
            with tm("signals_download"):
                host = {c: (x[0].cpu().numpy(), x[1].cpu().numpy()) for c, x in vod.items()}
            np.save(tmps[v] / "p.npy", p.cpu().numpy().astype(np.float32))
            io.append(wr.submit(write_signals, tmps[v], host))
            prepared.append(vod)
            vods.append((v, n, mode, audio_s))
            del cqt, emb, vod, host
        del s1  # Stage-1 is done; return its working blocks before the alignment allocates its own
        torch.cuda.empty_cache()
        with tm("align"):
            res = GB.align_vods(prepared, bank, env["csr"], cfg, TU.HOP_S)
        del prepared
        peak = torch.cuda.max_memory_allocated() / 2**20
        with tm("signals_write_wait"):
            for f in io:
                f.result()
        with tm("submit"):
            futs = {}
            names = np.array([idx.idx_to_canonical_id.get(s, "") for s in range(int(idx.song_ids.max()) + 1)])
            wall, cpu = time.perf_counter() - t0, time.process_time() - c0
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            tot = sum(n for _, n, _, _ in vods)
            for k, (v, n, mode, audio_s) in enumerate(vods):
                cands, align = GB.vod_tables(k, res, names, cfg)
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
          f"{res['n_cand_jobs']} candidate + {res['n_locked_jobs']} locked-song alignments in {bank.stats['batches']} batches, "
          f"{res['rounds']} rounds; peak VRAM {peak:.0f} MiB allocated, {torch.cuda.max_memory_reserved() / 2**20:.0f} reserved")
    print("  " + ", ".join(f"{k} {v:.2f}" for k, v in tm.items()), flush=True)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--vids", nargs="*", help="default: every dev VOD in eval/live_sing_range")
    ap.add_argument("--out", type=Path, default=TU.CACHE_DIR)
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--model", type=Path, default=RELEASE_MODEL, help="must be the model the DB was embedded with")
    ap.add_argument("--head", type=Path, default=None, help="singing head trained on --model's features; required with another model")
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
    missing = [v for v in todo if not (AUDIO_DIR / f"{v}.opus").exists()]
    for v in missing:
        print(f"{v}: no audio at {AUDIO_DIR / f'{v}.opus'}, skipped", flush=True)
    todo = [v for v in todo if v not in missing]
    if not todo:
        return
    db_sha = TU.sha256_file(TU.DB_PATH)
    if TU.DB_PATH == TU.RELEASE_DB_PATH and db_sha != RELEASE_DB_SHA256:
        raise SystemExit(f"{TU.DB_PATH} sha256 {db_sha} != release {RELEASE_DB_SHA256}")
    cat = SongCatalog.load(TU.WORKS_PATH)
    db0 = ExternalVectorDB.load(TU.DB_PATH)
    if TU.DB_PATH != TU.RELEASE_DB_PATH and db0.model_id != model_id(a.model):
        raise SystemExit(f"{TU.DB_PATH} was embedded with {db0.model_id}, not {a.model} ({model_id(a.model)})")
    idx = db0.to_shingle_index(cat)
    uuid_to_aids = GB.song_arrangements(idx)  # CPU: the GPU half (ref_hubness) runs after the fork
    csr = GB.sid_csr(idx, uuid_to_aids)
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
        model = load_model(a.model)
        ref_hub = GB.ref_hubness(idx)
        env = {"model": model, "model_name": a.model.stem, "head": a.head, "idx": idx, "ref_hub": ref_hub, "db": tdb, "cfg": cfg,
               "uuid_to_aids": uuid_to_aids, "csr": csr, "db_sha": db_sha, "setup_s": time.perf_counter() - t0,
               "works_sha": hashlib.sha256(TU.WORKS_PATH.read_bytes()).hexdigest()}
        build_all(todo, AUDIO_DIR, a.out, env, pool)


if __name__ == "__main__":
    main()
