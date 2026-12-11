"""Build per-video demo timelines (v0.5.0 model + DB) for the web demo.

Pipeline per 2 s step (progressive 8 s -> 16 s -> 24 s context):
  Stage-1  get_stage1_top_candidates over the shingles that fall in the context
           (1 / 5 / 9 shingles at a 2 s hop), scored like ShingleIndex.match_long_context
           (top-3 + coverage blend, margin_alpha=0.8).
  Stage-2/3  one Stage3StreamTracker per context length, default thresholds.

Null decision: the tracker lock state. A step is a song if the shortest context
whose tracker is locked reports it (progressive: 8 s first, then 16 s, then 24 s);
otherwise it is null ("no song in DB"). No threshold was calibrated on these VODs;
only existing Stage3StreamTracker constants are used. The one scaling is
max_miss_streak 4 -> 8, because the step is 2 s instead of 4 s (same 16 s bridge).

Audio is read from local files only and is never copied into the site.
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

from live_caught.catalog import SongCatalog
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.retrieval import get_stage1_top_candidates
from live_caught.signals import extract_multisignal
from live_caught.tracking import Stage3StreamTracker, StreamTrackerConfig, finalize_stream_segments
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
FPS = 25.0
HOP_S = 2.0
HOP_F = 50
SHINGLE_F = 200
CTX = {8: 1, 16: 5, 24: 9}  # context seconds -> shingle count
MARGIN_ALPHA = 0.8

META = {
    "y6AVt4Q3aCg": ("[2026/10/08] 2.0 두간 마지막 노래방", 11759),
    "qeb-JSvRrsU": ("[2026/10/31] 싱크룸 (with. 슈향, 미사키 하루, 옥우)", 15060),
}


def encode_all(model, cqt: np.ndarray, chunk: int = 256) -> np.ndarray:
    n = (cqt.shape[1] - SHINGLE_F) // HOP_F + 1
    out = []
    for a in range(0, n, chunk):
        b = min(n, a + chunk)
        seg = cqt[:, a * HOP_F : (b - 1) * HOP_F + SHINGLE_F]
        sh = np.stack([seg[:, k * HOP_F : k * HOP_F + SHINGLE_F] for k in range(b - a)])
        m = sh.mean(axis=(1, 2), keepdims=True)
        sd = sh.std(axis=(1, 2), keepdims=True) + 1e-4
        x = torch.from_numpy(((sh - m) / sd)[:, None].astype(np.float32)).cuda()
        with torch.no_grad(), torch.autocast(device_type="cuda", dtype=torch.bfloat16):
            z = model(x)
        out.append(z.float().cpu().numpy())
    return np.concatenate(out)


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("video_id")
    ap.add_argument("--audio", type=Path, required=True)
    ap.add_argument("--out", type=Path, default=ROOT / "web" / "public" / "timelines")
    ap.add_argument("--max-s", type=float, default=None, help="timing slice only")
    a = ap.parse_args()

    title, dur = META[a.video_id]
    cat = SongCatalog.load(ROOT / "catalog" / "works.jsonl")
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(
        torch.load(ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt", map_location="cuda", weights_only=True)
    )
    db = ExternalVectorDB.load(ROOT / "artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz")
    idx = db.to_shingle_index(cat)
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
    aud = decode_audio_16k_mono(a.audio, sample_rate=16_000)
    if a.max_s:
        aud = aud[: int(a.max_s * 16_000)]
    cqt = fe.log_cqt(aud, cmvn=False)
    emb = encode_all(model, cqt)
    n_sh = len(emb)
    print(f"audio {len(aud)/16000:.0f}s, {n_sh} shingles encoded in {time.perf_counter()-t0:.0f}s", flush=True)

    cfg = replace(StreamTrackerConfig(), max_miss_streak=8)
    trackers = {c: Stage3StreamTracker(db, uuid_to_aids, cat, cfg) for c in CTX}
    chosen = []  # WindowObservation per step (chosen context)
    steps = []
    t1 = time.perf_counter()
    for i in range(n_sh):
        res = {}
        for c, m in CTX.items():
            j = min(n_sh, i + m)
            qe = emb[i:j]
            qo = np.arange(i, j) * HOP_S - i * HOP_S
            cands = get_stage1_top_candidates(idx, ref_hub, qe, qo, top_k=6)
            t_start = i * HOP_S
            f0 = i * HOP_F
            q_sig = extract_multisignal(cqt[:, f0 : f0 + int(c * FPS)])
            obs = trackers[c].step(t_start, t_start + c, q_sig, cands)
            res[c] = (obs, cands, trackers[c].active_song is not None and obs.tracked)
        pick = next((c for c in (8, 16, 24) if res[c][2]), None)
        c_use = pick or 24
        obs, cands, locked = res[c_use]
        chosen.append(obs)
        best: dict[str, float] = {}
        for u, _, _, s1 in cands:  # dedupe per song_id (best arrangement score)
            best[u] = max(best.get(u, -1e9), float(s1))
        top = sorted(best.items(), key=lambda kv: kv[1], reverse=True)[:5]
        steps.append((i * HOP_S, c_use, locked, [(u, round(v, 3)) for u, v in top]))
        if i % 300 == 0:
            el = time.perf_counter() - t1
            print(f"step {i}/{n_sh} elapsed {el:.0f}s eta {el/(i+1)*(n_sh-i-1):.0f}s", flush=True)

    segs = finalize_stream_segments(chosen, db, uuid_to_aids, cat, full_cqt=cqt, fps=FPS, ctx_s=16.0, config=cfg)

    out = {
        "video_id": a.video_id,
        "title": title,
        "duration_s": dur,
        "model": "cqt_resnet_p_db_only_8s_v0.5.0",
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
        # per step: t, ctx (8/16/24), n = null flag, k = [{s: song_id, v: score}]; metadata lives in web/public/works.json
        "steps": [
            {"t": t, "c": c, "n": not locked, "k": [{"s": u, "v": v} for u, v in cl]}
            for t, c, locked, cl in steps
        ],
    }
    a.out.mkdir(parents=True, exist_ok=True)
    p = a.out / f"{a.video_id}.json"
    p.write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")), encoding="utf-8")
    print(f"wrote {p} ({p.stat().st_size/1e6:.2f} MB), {len(segs)} segments, total {time.perf_counter()-t0:.0f}s")
    for s in out["segments"]:
        m, ss = divmod(int(s["start_s"]), 60)
        print(f"  {m//60}:{m%60:02d}:{ss:02d}  {s['song_id']}  conf={s['confidence']}")


if __name__ == "__main__":
    sys.exit(main())
