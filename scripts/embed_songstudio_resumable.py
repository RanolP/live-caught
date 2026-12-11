"""Resumable wrapper around the embed_new_sources path: saves the DB and a progress file every N sources."""
from __future__ import annotations
import argparse, hashlib, json, os, sys, tempfile, time
from pathlib import Path
import numpy as np, torch
sys.path.insert(0, str(Path(__file__).parent))
from build_v030_db import encode_cqt_gpu, yt_fetch_url
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.signals import extract_multisignal
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
REL = ROOT / "artifacts" / "release"

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True)
    ap.add_argument("--progress", type=Path, required=True)
    ap.add_argument("--db", type=Path, default=REL / "live_caught_music_db_v0.6.0-dev.lcvdb.npz")
    ap.add_argument("--ckpt", type=Path, default=REL / "cqt_resnet_p_db_only_8s_v0.5.0.pt")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cqt_cache_sources")
    ap.add_argument("--every", type=int, default=25)
    ap.add_argument("--gpu-gb", type=float, default=3.0)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(min(1.0, a.gpu_gb / (torch.cuda.get_device_properties(0).total_memory / 2**30)))
    recs = [json.loads(l) for l in a.records.read_text().splitlines() if l.strip()]
    done = {}
    if a.progress.exists():
        for l in a.progress.read_text().splitlines():
            if l.strip():
                r = json.loads(l); done[r["url"]] = r["status"]
    db = ExternalVectorDB.load(a.db)
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(torch.load(a.ckpt, map_location="cuda", weights_only=True))
    a.cache.mkdir(parents=True, exist_ok=True)
    todo = [r for r in recs if r["url"] not in done]
    print(f"total {len(recs)} already {len(recs)-len(todo)} todo {len(todo)}", flush=True)
    pend, ok, fail, t0 = [], 0, 0, time.perf_counter()
    def flush():
        nonlocal pend
        db.save(a.db)
        with a.progress.open("a") as f:
            for u, s in pend:
                f.write(json.dumps({"url": u, "status": s}) + "\n")
        pend = []
    with tempfile.TemporaryDirectory(prefix="lc_ss_") as tmp:
        for i, rec in enumerate(todo):
            url = rec["url"]
            cp = a.cache / f"{hashlib.sha1(url.encode()).hexdigest()[:20]}.npy"
            cqt, status = None, "ok"
            if cp.exists():
                cqt = np.load(cp).astype(np.float32)
            else:
                p = yt_fetch_url(url, Path(tmp), f"s_{i:04d}", None)
                if p is None:
                    status = "fail_download"
                else:
                    try:
                        cqt = fe.log_cqt(decode_audio_16k_mono(p, sample_rate=16_000), cmvn=False)
                        np.save(cp, cqt.astype(np.float16))
                    except Exception as e:
                        status = "fail_decode"
                    finally:
                        p.unlink(missing_ok=True)
            if cqt is not None and cqt.shape[1] < 200:
                status = "fail_short"
            if status == "ok":
                e, o = encode_cqt_gpu(model, fe, cqt, window_s=8.0, hop_s=2.0)
                db.add_song(rec["song_id"], e, o, stage2_track=extract_multisignal(cqt))
                ok += 1
            else:
                fail += 1
                print("  FAIL", status, rec["kind"], url, flush=True)
            pend.append((url, status))
            n = i + 1
            if n == 50 and fail / 50 > 0.10:
                flush(); print(f"ABORT: {fail}/50 failed in first 50", flush=True); sys.exit(3)
            if n % a.every == 0:
                flush()
                print(f"[{n}/{len(todo)}] ok {ok} fail {fail} {time.perf_counter()-t0:.0f}s gpu_peak {torch.cuda.max_memory_allocated()/2**30:.2f}GB", flush=True)
    flush()
    print(f"DONE ok {ok} fail {fail} wall {time.perf_counter()-t0:.0f}s", flush=True)

if __name__ == "__main__":
    main()
