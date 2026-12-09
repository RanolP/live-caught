"""Stream-embed a delta of `(song_id, kind, url)` source recipes into an existing Music Vector DB.

For each record: stream audio via yt-dlp to a temp dir (or reuse the float16 CQT cached in
`data/cqt_cache_sources/<sha1(url)[:20]>.npy`), log-CQT, Stage-2 multisignal, Stage-1 shingles,
`db.add_song(...)`, then delete the temp audio. Zero raw audio blobs are kept.

Usage:
  YT_COOKIES_FROM_BROWSER="firefox:/path/to/profile" uv run python scripts/embed_new_sources.py \
      --records new_records.jsonl [--db artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz]
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import tempfile
import time

import numpy as np
import torch

from build_v030_db import encode_cqt_gpu, yt_fetch_url
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.signals import extract_multisignal
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
REL_DIR = ROOT / "artifacts" / "release"


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--records", type=Path, required=True, help="JSONL of {song_id, kind, url}")
    ap.add_argument("--db", type=Path, default=REL_DIR / "live_caught_music_db_v0.5.0.lcvdb.npz")
    ap.add_argument("--ckpt", type=Path, default=REL_DIR / "cqt_resnet_p_db_only_8s_v0.5.0.pt")
    ap.add_argument("--cache", type=Path, default=ROOT / "data" / "cqt_cache_sources")
    ap.add_argument("--cookies-from-browser", default=os.environ.get("YT_COOKIES_FROM_BROWSER"))
    args = ap.parse_args()

    recs = [json.loads(l) for l in args.records.read_text(encoding="utf-8").splitlines() if l.strip()]
    db = ExternalVectorDB.load(args.db)
    n_songs0, n_arr0 = len(db._song_ids), db._next_arr_id
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(torch.load(args.ckpt, map_location="cuda", weights_only=True))
    args.cache.mkdir(parents=True, exist_ok=True)

    ok, failed = 0, []
    t0 = time.perf_counter()
    with tempfile.TemporaryDirectory(prefix="lc_delta_") as tmp:
        for i, rec in enumerate(recs):
            url = rec["url"]
            cp = args.cache / f"{hashlib.sha1(url.encode('utf-8')).hexdigest()[:20]}.npy"
            cqt = None
            if cp.exists():
                cqt = np.load(cp).astype(np.float32)
            else:
                p = yt_fetch_url(url, Path(tmp), f"d_{i:04d}", args.cookies_from_browser)
                if p is None:
                    print(f"  FAIL download {rec['kind']} {url}", flush=True)
                    failed.append(rec)
                    continue
                try:
                    cqt = fe.log_cqt(decode_audio_16k_mono(p, sample_rate=16_000), cmvn=False)
                    np.save(cp, cqt.astype(np.float16))
                finally:
                    p.unlink(missing_ok=True)
            if cqt.shape[1] < 200:
                print(f"  FAIL too short {url}", flush=True)
                failed.append(rec)
                continue
            e, o = encode_cqt_gpu(model, fe, cqt, window_s=8.0, hop_s=2.0)
            db.add_song(rec["song_id"], e, o, stage2_track=extract_multisignal(cqt))
            ok += 1
            print(f"  [{i + 1}/{len(recs)}] ok {rec['kind']} {url}", flush=True)

    nbytes = db.save(args.db)
    print(
        f"embedded {ok}/{len(recs)} in {time.perf_counter() - t0:.0f}s | songs {n_songs0}->{len(db._song_ids)} "
        f"arrangements {n_arr0}->{db._next_arr_id} | {nbytes / 1024 / 1024:.2f} MB"
    )
    if failed:
        print("FAILED:", json.dumps(failed, ensure_ascii=False))


if __name__ == "__main__":
    main()
