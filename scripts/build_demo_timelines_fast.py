"""GPU-batched version of build_demo_timelines.py (same pipeline, thresholds and output format).

Stage-1 (matmul + CSLS + top-k) runs once for all shingles on CUDA; Stage-2 alignments for every
tracker step are batched on CUDA; the Stage-3 trackers stay sequential on the CPU.
Optional: per-step `p` = singing probability from the 8 s window starting at that step.
"""

from __future__ import annotations

import argparse
import json
import sys
import time
from dataclasses import replace
from pathlib import Path

import numpy as np
import torch

import live_caught.tracking as tracking
from live_caught.catalog import SongCatalog
from live_caught.dbbuild import model_id
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.gpu_align import CachedDB, GpuAligner, plan_step_jobs
from live_caught.gpu_stage1 import Stage1Cache
from live_caught.pcm_cache import load_pcm_16k
from live_caught.models import CQTResNetPrecision
from live_caught.range_eval import final_timeline
from live_caught.signals import extract_multisignal
from live_caught.singing import smooth_singing
from live_caught.tracking import Stage3StreamTracker, StreamTrackerConfig, finalize_stream_segments
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
FPS = 25.0
HOP_S = 2.0
HOP_F = 50
SHINGLE_F = 200
CTX = {8: 1, 16: 5, 24: 9}
FAST_C = 5  # --fast-lock: an extra 5 s context fed by 5 s embeddings, used for the live list only

META = {
    "y6AVt4Q3aCg": ("[2026/10/08] 2.0 두간 마지막 노래방", 11759),
    "qeb-JSvRrsU": ("[2026/10/31] 싱크룸 (with. 슈향, 미사키 하루, 옥우)", 15060),
    "3TCowdo4WN4": ("2026.08.29 / 노래방 쿄라오케", 5632),
    "8Xlc9NOKjMY": ("2026.09.04 / 요라오케 노래방", 6551),
}


def encode_all(model, cqt: np.ndarray, chunk: int = 256, singing: bool = False, head: Path | None = None,
               win: int = SHINGLE_F):
    n = (cqt.shape[1] - win) // HOP_F + 1
    embs, ps = [], []
    if singing:
        from live_caught.singing import DEFAULT_CKPT, encode_with_singing
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        seg = cqt[:, a * HOP_F : (b - 1) * HOP_F + win]
        sh = np.stack([seg[:, k * HOP_F : k * HOP_F + win] for k in range(b - a)])
        if singing:
            z, p = encode_with_singing(model, sh, path=head or DEFAULT_CKPT)
            embs.append(z)
            ps.append(p)
        else:
            m = sh.mean(axis=(1, 2), keepdims=True)
            sd = sh.std(axis=(1, 2), keepdims=True) + 1e-4
            x = torch.from_numpy(((sh - m) / sd)[:, None].astype(np.float32)).cuda()
            with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(x)
            embs.append(z.float().cpu().numpy())
    return np.concatenate(embs), (np.concatenate(ps) if singing else None)


RELEASE_MODEL = ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt"
MAX_S = None
VERIFY_EMB = False
RELEASE_DB_SHA256 = "7a6993a7972f915601fee9ea6ac7fea60da204e032514cbe803146a9f9462d4c"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "timelines")
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--works", type=Path, default=ROOT / "artifacts/release/catalog_works_v0.5.0.jsonl")
    ap.add_argument("--emit-live", action="store_true", help="also write `live`: tracker active song per step, emitted at t+c (LiveSingRangeEval)")
    ap.add_argument("--singing", action="store_true", help="also write per-step singing probability p")
    ap.add_argument("--model", type=Path, default=RELEASE_MODEL, help="must be the model --db was embedded with")
    ap.add_argument("--head", type=Path, default=None, help="singing head trained on --model's features")
    ap.add_argument("--tracker", type=json.loads, default={}, help="JSON object of StreamTrackerConfig overrides")
    ap.add_argument("--viterbi", type=float, nargs=2, metavar=("BIAS", "PENALTY"), default=None,
                    help="also write `ranges`: the final timeline with the singing state smoothed by smooth_singing")
    ap.add_argument("--fast-lock", action="store_true",
                    help=f"add a {FAST_C} s context (5 s embeddings, Stage-1 M=1) that the live list tries first; "
                         "the offline segments still come from the 8/16/24 s contexts")
    ap.add_argument("--refine", action="store_true",
                    help="refine `ranges` boundaries offline: full-song alignment change-point for DB songs, "
                         "CQT music-continuity walk for Unknown Song (live_caught.refine)")
    ap.add_argument("--zm-stage2", action="store_true",
                    help="Stage-2 on per-frame zero-mean chroma (signals.STAGE2_ZERO_MEAN); needs --tracker thresholds "
                         "for the zero-mean peak_z/score scale (docs/experiments.md section 7)")
    a = ap.parse_args()
    if a.zm_stage2:
        import live_caught.signals as _signals
        _signals.STAGE2_ZERO_MEAN = True
    if a.refine and not a.viterbi:
        ap.error("--refine needs --viterbi")
    if a.model != RELEASE_MODEL and (a.db is None or (a.singing and a.head is None)):
        ap.error("--model needs the --db embedded with it, and its own --head with --singing")
    if a.viterbi and not a.singing:
        ap.error("--viterbi needs --singing")
    db_explicit = a.db is not None
    if a.db is None:
        a.db = ROOT / "artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz"
    T: dict[str, float] = {}

    title, dur = META.get(a.video_id, (a.video_id, 0))
    cat = SongCatalog.load(a.works)
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    sd = torch.load(a.model, map_location="cuda", weights_only=True)
    model = CQTResNetPrecision(base_c=sd["stem.0.weight"].shape[0]).cuda().eval()
    model.load_state_dict(sd)
    import hashlib
    h = hashlib.sha256()
    with open(a.db, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    print(f"db {a.db} sha256 {h.hexdigest()}", flush=True)
    if not db_explicit and h.hexdigest() != RELEASE_DB_SHA256:
        raise SystemExit(f"default DB sha256 {h.hexdigest()} != release {RELEASE_DB_SHA256}; pass --db explicitly")
    print(f"works {a.works} sha256 {hashlib.sha256(a.works.read_bytes()).hexdigest()}", flush=True)
    db0 = ExternalVectorDB.load(a.db)
    if db_explicit and a.model != RELEASE_MODEL and db0.model_id != model_id(a.model):
        raise SystemExit(f"{a.db} was embedded with {db0.model_id}, not {a.model} ({model_id(a.model)})")
    db = CachedDB(db0)
    idx = db0.to_shingle_index(cat)
    E = idx.embeddings
    uuid_to_aids: dict[str, list[int]] = {}
    for s, ar in set(zip(idx.song_ids.tolist(), idx.arrangement_ids.tolist())):
        uuid_to_aids.setdefault(idx.idx_to_canonical_id[s], []).append(ar)
    rng = np.random.default_rng(0)
    sub = torch.from_numpy(E[rng.choice(len(E), 2000, replace=False)]).cuda()
    Eg = torch.from_numpy(E).cuda()
    ref_hub = np.concatenate(
        [torch.topk(Eg[i : i + 16384] @ sub.T, k=20, dim=1).values.mean(dim=1).cpu().numpy() for i in range(0, len(E), 16384)]
    )
    del Eg, sub

    t0 = time.perf_counter()
    aud, decode_mode = load_pcm_16k(a.audio, MAX_S)
    T["decode"] = time.perf_counter() - t0
    print(f"decode {decode_mode}: {T['decode']:.1f}s", flush=True)
    t = time.perf_counter()
    cqt = fe.log_cqt(aud, cmvn=False)
    torch.cuda.synchronize()
    T["cqt"] = time.perf_counter() - t
    t = time.perf_counter()
    emb, p_sing = encode_all(model, cqt, singing=a.singing, head=a.head)
    T["encode"] = time.perf_counter() - t
    if a.singing and VERIFY_EMB:
        emb0, _ = encode_all(model, cqt[:, : 200 + 50 * 600], singing=False)
        print(f"emb max abs diff (singing path vs plain, {len(emb0)} shingles): {np.abs(emb[: len(emb0)] - emb0).max():.2e}")
    n_sh = len(emb)
    print(f"audio {len(aud)/16000:.0f}s, {n_sh} shingles", flush=True)

    t = time.perf_counter()
    s1 = Stage1Cache(idx, ref_hub, emb)
    s1_by_c = {c: s1 for c in CTX}
    ctxs = dict(CTX)
    if a.fast_lock:
        emb5, _ = encode_all(model, cqt, win=FAST_C * int(FPS))
        s1_by_c[FAST_C] = Stage1Cache(idx, ref_hub, emb5[:n_sh])
        ctxs = {FAST_C: 1} | ctxs
    T["stage1_gpu"] = time.perf_counter() - t

    aligner = GpuAligner()
    tracking.align_multisignal_fft = aligner.align  # trackers resolve this name at call time

    cfg = replace(StreamTrackerConfig(), **({"max_miss_streak": 8} | a.tracker))
    trackers = {c: Stage3StreamTracker(db, uuid_to_aids, cat, cfg) for c in ctxs}
    chosen, steps, live = [], [], []
    T["vote"] = T["extract"] = T["stage2_gpu"] = T["track"] = 0.0
    pc = time.perf_counter
    t1 = pc()
    for i in range(n_sh):
        res = {}
        t_start = i * HOP_S
        f0 = i * HOP_F
        work = {}
        for c, m in ctxs.items():
            ta = pc()
            cands = s1_by_c[c].candidates(i, m, top_k=6)
            tb = pc()
            q_sig = extract_multisignal(cqt[:, f0 : f0 + int(c * FPS)])
            tc = pc()
            jobs = plan_step_jobs(trackers[c], q_sig, cands, db, uuid_to_aids, cfg, t_start)
            aligner.prefetch(q_sig, jobs)
            td = pc()
            work[c] = (q_sig, cands)
            T["vote"] += tb - ta
            T["extract"] += tc - tb
            T["stage2_gpu"] += td - tc
        te = pc()
        for c in ctxs:
            q_sig, cands = work[c]
            obs = trackers[c].step(t_start, t_start + c, q_sig, cands)
            res[c] = (obs, cands, trackers[c].active_song is not None and obs.tracked)
        aligner.clear()
        T["track"] += pc() - te
        pick = next((c for c in (8, 16, 24) if res[c][2]), None)
        c_use = pick or 24
        obs, cands, locked = res[c_use]
        chosen.append(obs)
        best: dict[str, float] = {}
        for u, _, _, s1v in cands:
            best[u] = max(best.get(u, -1e9), float(s1v))
        top = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:5]
        c_live = next((c for c in ctxs if res[c][2]), c_use)  # ctxs is ordered shortest first
        act = trackers[c_live].active_song
        live.append((round(t_start + c_live, 1), act["song_id"] if (res[c_live][2] and act is not None) else None))
        steps.append((i * HOP_S, c_use, locked, [(u, round(v, 3)) for u, v in top]))
        if i % 300 == 0:
            el = pc() - t1
            print(f"step {i}/{n_sh} elapsed {el:.0f}s eta {el/(i+1)*(n_sh-i-1):.0f}s", flush=True)
    T["loop"] = pc() - t1
    fb = aligner.fallbacks
    aligner.fallbacks = 0
    t = pc()
    segs = finalize_stream_segments(chosen, db, uuid_to_aids, cat, full_cqt=cqt, fps=FPS, ctx_s=16.0, config=cfg)
    T["finalize"] = pc() - t

    out = {
        "video_id": a.video_id,
        "title": title,
        "duration_s": dur,
        "model": a.model.stem,
        "hop_s": HOP_S,
        "segments": [
            {
                "start_s": round(s.start_s, 1),
                "end_s": round(s.end_s, 1),
                "song_id": s.song_id,
                "confidence": round(float(s.score_mean), 3),
            }
            for s in segs
        ],
        "steps": [
            {"t": t_, "c": c, "n": not locked, "k": [{"s": u, "v": v} for u, v in cl]}
            for t_, c, locked, cl in steps
        ],
    }
    if a.emit_live:
        out["live"] = [{"t": t_, "s": sid} for t_, sid in live]
    if p_sing is not None:
        for k, st in enumerate(out["steps"]):
            st["p"] = round(float(p_sing[k]), 3)
    if a.viterbi:
        sung = smooth_singing(p_sing, *a.viterbi)
        tl = out | {"steps": [{"t": st["t"], "p": float(q)} for st, q in zip(out["steps"], sung)]}
        rs = final_timeline(tl, dur or len(aud) / 16000)
        if a.refine:
            from live_caught.refine import refine_timeline
            t = pc()
            rs, out["segments_refined"] = refine_timeline(
                tl, dur or len(aud) / 16000, extract_multisignal(cqt), cqt, db, uuid_to_aids
            )
            T["refine"] = pc() - t
        out["ranges"] = [{"start_s": round(x.start, 1), "end_s": round(x.end, 1), "label": x.label} for x in rs]
    import resource
    out["cost"] = {
        "cpu_s": round(time.process_time(), 1),  # whole process incl. model/DB load; GPU work excluded
        "wall_s": round(pc() - t0, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        "audio_s": round(len(aud) / 16000, 1),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / f"{a.video_id}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    total = pc() - t0
    print(f"wrote {p} ({p.stat().st_size/1e6:.2f} MB), {len(segs)} segments, total {total:.0f}s")
    print(f"loop {n_sh/T['loop']:.1f} steps/s (baseline 8.7); loop fallbacks to CPU aligner: {fb}; hits {aligner.hits}")
    print("timings(s): " + ", ".join(f"{k}={v:.1f}" for k, v in T.items()))
    print(f"peak GPU mem allocated {torch.cuda.max_memory_allocated()/2**20:.0f} MiB")


if __name__ == "__main__":
    sys.exit(main())
