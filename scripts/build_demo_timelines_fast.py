"""Build one VOD's stream timeline (the release timelines, scripts/release.py).

One pipeline, shared with scripts/build_tuning_cache.py:
  1. log-CQT, embeddings and singing p of every 2 s step (live_caught.gpu_batch, GPU)
  2. Stage-1 candidates and Stage-2 query signals of every step and context, then every Stage-2 alignment the
     trackers will ask for, batched over the whole VOD (gpu_batch.prepare_vod / align_vods)
  3. the Stage-3 trackers (one per 8/16/24 s context, plus 5 s with --fast-lock) run sequentially on the CPU over
     those tables, and finalize (live_caught.stream_replay.replay)
Optional: per-step `p` = singing probability from the 8 s window starting at that step.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import resource
import sys
import time
from dataclasses import replace
from functools import lru_cache
from pathlib import Path

import numpy as np
import torch

from live_caught import gpu_batch as GB
from live_caught.catalog import SongCatalog
from live_caught.dbbuild import model_id, source_key
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import load_encoder
from live_caught.pcm_cache import load_pcm_16k
from live_caught.position import unpack_rows
from live_caught.range_eval import final_timeline
from live_caught.singing import DEFAULT_CKPT, SingingHead, smooth_singing
from live_caught.song_position import follow_positions
from live_caught.stream_replay import CTX, HOP_S, PIPELINE_OVERRIDES, TrackDB, VodTables, replay
from live_caught.tracking import StreamTrackerConfig
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
FPS = 25.0
FAST_C = 5  # --fast-lock: an extra 5 s context fed by 5 s embeddings, used for the live list only

META = {
    "y6AVt4Q3aCg": ("[2026/10/08] 2.0 두간 마지막 노래방", 11759),
    "qeb-JSvRrsU": ("[2026/10/31] 싱크룸 (with. 슈향, 미사키 하루, 옥우)", 15060),
    "3TCowdo4WN4": ("2026.08.29 / 노래방 쿄라오케", 5632),
    "8Xlc9NOKjMY": ("2026.09.04 / 요라오케 노래방", 6551),
}

RELEASE_MODEL = ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt"
RELEASE_DB = ROOT / "artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz"
RELEASE_DB_SHA256 = "7a6993a7972f915601fee9ea6ac7fea60da204e032514cbe803146a9f9462d4c"
MAX_S = None


def sha256_file(p: Path) -> str:
    h = hashlib.sha256()
    with open(p, "rb") as f:
        for blk in iter(lambda: f.read(1 << 22), b""):
            h.update(blk)
    return h.hexdigest()


def load_model(path: Path):
    return load_encoder(path, "cuda").eval()


def positions(tl: dict, cqt: np.ndarray, db: ExternalVectorDB, works: Path) -> list[dict]:
    """follow_positions with each recording named by its source key, which stays the same between DB versions."""
    rows = lru_cache(None)(lambda aid: torch.from_numpy(unpack_rows(db._level_rows[aid])).float() if aid in db._level_rows else None)
    out = follow_positions(tl["live"], tl["observations"], torch.from_numpy(np.asarray(cqt)), rows)
    shown = {p["s"] for p in out if p["aid"] is not None}
    row_sids, row_aids = np.concatenate(db._row_sids), np.concatenate(db._row_aids)
    names = {}
    for w in map(json.loads, filter(str.strip, works.read_text(encoding="utf-8").splitlines())):
        if w["id"] not in shown:
            continue
        sid = db._sid_to_idx[w["id"]]
        aids = np.unique(row_aids[row_sids == sid]).tolist()
        # build_db.py adds a work's sources in this order
        keys = [source_key(u) for _, u in sorted(w["sources"].items())]
        if len(aids) == len(keys):
            names |= dict(zip(aids, keys))
        else:  # a source without embeddings was left out of the DB, and which one is not recorded
            print(f"{w['id']}: {len(aids)} recordings in the DB, {len(keys)} in {works}: position left unnamed")
    return [{"t": p["t"], "s": p["s"], "zero": p["zero"], "src": names.get(p["aid"])} for p in out]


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
    ap.add_argument("--start-net", type=Path, default=None,
                    help="with --refine: start-of-song net weights (live_caught.start_net) that place every song start")
    ap.add_argument("--zm-stage2", action="store_true",
                    help="Stage-2 on per-frame zero-mean chroma (signals.STAGE2_ZERO_MEAN); needs --tracker thresholds "
                         "for the zero-mean peak_z/score scale (docs/experiments.md section 7)")
    a = ap.parse_args()
    if a.zm_stage2:
        import live_caught.signals as _signals
        _signals.STAGE2_ZERO_MEAN = True
    if a.refine and not a.viterbi:
        ap.error("--refine needs --viterbi")
    if a.start_net and not a.refine:
        ap.error("--start-net needs --refine")
    if a.model != RELEASE_MODEL and (a.db is None or (a.singing and a.head is None)):
        ap.error("--model needs the --db embedded with it, and its own --head with --singing")
    if a.viterbi and not a.singing:
        ap.error("--viterbi needs --singing")
    db_explicit = a.db is not None
    if a.db is None:
        a.db = RELEASE_DB
    T: dict[str, float] = {}
    pc = time.perf_counter

    title, dur = META.get(a.video_id, (a.video_id, 0))
    cat = SongCatalog.load(a.works)
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = load_model(a.model)
    head = SingingHead(a.head or DEFAULT_CKPT).net.cuda() if a.singing else None
    db_sha = sha256_file(a.db)
    print(f"db {a.db} sha256 {db_sha}", flush=True)
    if not db_explicit and db_sha != RELEASE_DB_SHA256:
        raise SystemExit(f"default DB sha256 {db_sha} != release {RELEASE_DB_SHA256}; pass --db explicitly")
    print(f"works {a.works} sha256 {hashlib.sha256(a.works.read_bytes()).hexdigest()}", flush=True)
    db0 = ExternalVectorDB.load(a.db)
    if db_explicit and a.model != RELEASE_MODEL and db0.model_id != model_id(a.model):
        raise SystemExit(f"{a.db} was embedded with {db0.model_id}, not {a.model} ({model_id(a.model)})")
    db = TrackDB(db0)
    idx = db0.to_shingle_index(cat)
    uuid_to_aids, ref_hub = GB.db_setup(idx)
    cfg = replace(StreamTrackerConfig(), **(PIPELINE_OVERRIDES | a.tracker))

    t0 = pc()
    aud, decode_mode = load_pcm_16k(a.audio, MAX_S)
    T["decode"] = pc() - t0
    print(f"decode {decode_mode}: {T['decode']:.1f}s", flush=True)
    t = pc()
    cqt_np = fe.log_cqt(aud, cmvn=False)  # the CPU frontend: the embeddings the DB and the eval were built with
    cqt = torch.from_numpy(cqt_np).cuda()
    torch.cuda.synchronize()
    T["cqt"] = pc() - t
    t = pc()
    # CMVN on the CPU copy: the shingle normalisation the DB embeddings and the singing head were built with
    cqt_cpu = torch.from_numpy(cqt_np)
    emb, p = GB.encode_gpu(model, head, cqt_cpu)
    ctx, by_ctx = dict(CTX), {}
    if a.fast_lock:
        by_ctx[FAST_C], _ = GB.encode_gpu(model, None, cqt_cpu, win_f=FAST_C * int(FPS))
        ctx = {FAST_C: 1} | ctx
    torch.cuda.synchronize()
    T["encode"] = pc() - t
    n = len(emb)
    print(f"audio {len(aud) / 16000:.0f}s, {n} steps", flush=True)

    t = pc()
    s1 = GB.Stage1Index(idx, ref_hub)
    bank = GB.RefBank(db.get_stage2_track, int(idx.arrangement_ids.max()) + 1)
    vod = GB.prepare_vod(s1, cqt, emb, ctx, by_ctx)
    torch.cuda.synchronize()
    T["stage1"] = pc() - t
    del s1, emb, by_ctx
    t = pc()
    res = GB.align_vods([vod], bank, GB.sid_csr(idx, uuid_to_aids), cfg, HOP_S)
    T["stage2"] = pc() - t
    t = pc()
    names = np.array([idx.idx_to_canonical_id.get(s, "") for s in range(int(idx.song_ids.max()) + 1)])
    cands, align = GB.vod_tables(0, res, names, cfg)
    q = {c: VodTables.split_q(Q.cpu().numpy(), QL.cpu().numpy()) for c, (Q, QL, *_) in vod.items()}
    tables = VodTables(n, q, cands, align)
    del vod, cqt
    T["tables"] = pc() - t
    t = pc()
    tl, rs = replay(tables, db, uuid_to_aids, cat, cfg, ctxs=tuple(ctx))
    T["track+finalize"] = pc() - t

    out = {"video_id": a.video_id, "title": title, "duration_s": dur, "model": a.model.stem, "hop_s": HOP_S,
           "segments": tl["segments"], "steps": tl["steps"]}
    if a.emit_live:
        t = pc()
        out["live"] = tl["live"]
        out["positions"] = positions(tl, cqt_np, db0, a.works)
        T["positions"] = pc() - t
    p_sing = p.cpu().numpy() if p is not None else None
    if p_sing is not None:
        for k, st in enumerate(out["steps"]):
            st["p"] = round(float(p_sing[k]), 3)
    if a.viterbi:
        sung = smooth_singing(p_sing, *a.viterbi)
        tlv = out | {"steps": [{"t": st["t"], "p": float(v)} for st, v in zip(out["steps"], sung)]}
        rng = final_timeline(tlv, dur or len(aud) / 16000)
        if a.refine:
            from live_caught.refine import refine_timeline
            from live_caught.signals import extract_multisignal
            from live_caught.start_net import load_start_nets
            t = pc()
            rng, out["segments_refined"] = refine_timeline(
                tlv, dur or len(aud) / 16000, extract_multisignal(cqt_np), cqt_np, db, uuid_to_aids,
                start_nets=load_start_nets(a.start_net) if a.start_net else None,
            )
            T["refine"] = pc() - t
        out["ranges"] = [{"start_s": round(x.start, 1), "end_s": round(x.end, 1), "label": x.label} for x in rng]
    out["cost"] = {
        "cpu_s": round(time.process_time(), 1),  # whole process incl. model/DB load; GPU work excluded
        "wall_s": round(pc() - t0, 1),
        "peak_rss_mb": round(resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024, 0),
        "peak_gpu_mb": round(torch.cuda.max_memory_allocated() / 2**20, 0),
        "audio_s": round(len(aud) / 16000, 1),
    }
    a.out.mkdir(parents=True, exist_ok=True)
    path = a.out / f"{a.video_id}.json"
    path.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {path} ({path.stat().st_size / 1e6:.2f} MB), {len(out['segments'])} segments, total {pc() - t0:.0f}s")
    print(f"alignments: {res['n_cand_jobs']} candidate + {res['n_locked_jobs']} locked-song on the GPU in {res['rounds']} rounds; "
          f"tracker lookups {rs['hits']}, misses (CPU aligner) {rs['misses']}")
    print("timings(s): " + ", ".join(f"{k}={v:.1f}" for k, v in T.items()))
    print(f"peak GPU mem allocated {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB")


if __name__ == "__main__":
    sys.exit(main())
