"""Build uniform 627-song v0.3.0 External INT8 Music DB (Stage-1 shingles + Stage-2 Bass/DLNCO/Onset tracks).

Uses:
  1. Cached float16 CQTs (`data/cqt_cache/`) for locally indexed songs (~3s)
  2. Direct URL stream-embed-and-delete from `catalog/sources.jsonl` for the remaining
     411 songs (zero search needed, zero raw audio blobs retained!).
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
import hashlib
import json
import os
from pathlib import Path
import shutil
import subprocess
import tempfile
import threading
import time

import numpy as np
import torch

from live_caught.catalog import SongCatalog
from live_caught.dataset import decode_audio_16k_mono, load_or_compute_cqt
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.signals import extract_multisignal
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
CACHE_DIR = ROOT / "data" / "cqt_cache"
REL_DIR = ROOT / "artifacts" / "release"
SOURCES_PATH = ROOT / "catalog" / "sources.jsonl"


@torch.no_grad()
def encode_cqt_gpu(model: torch.nn.Module, fe: LogFreqFrontend, cqt: np.ndarray, window_s: float = 8.0, hop_s: float = 2.0):
    shingles, offsets = fe.slice_shingles(cqt, window_s=window_s, hop_s=hop_s)
    m = shingles.mean(axis=(1, 2), keepdims=True)
    sd = shingles.std(axis=(1, 2), keepdims=True) + 1e-4
    shingles = ((shingles - m) / sd)[:, None, :, :]
    x = torch.from_numpy(shingles).cuda()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = model(x)
    return z.float().cpu().numpy(), offsets


def yt_fetch_url(url: str, tmp_dir: Path, stem: str, cookies_from_browser: str | None) -> Path | None:
    out_tmpl = str(tmp_dir / f"{stem}.%(ext)s")
    cmd = [
        "uvx",
        "--from",
        "yt-dlp[default]",
        "yt-dlp",
        "--js-runtimes",
        "node",
        "--no-playlist",
        "--quiet",
        "--no-warnings",
        "--sleep-requests",
        "0.2",
        "-f",
        "bestaudio[ext=webm]/bestaudio/best",
        "-x",
        "--audio-format",
        "opus",
        "--audio-quality",
        "64K",
        "--print",
        "after_move:%(filepath)s",
        "-o",
        out_tmpl,
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd.append(url)
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90)
    except Exception:
        return None
    for line in proc.stdout.splitlines():
        p = Path(line.strip())
        if p.exists() and p.stat().st_size > 10_000:
            return p
    return None


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--workers", type=int, default=8)
    parser.add_argument("--cookies-from-browser", type=str, default=os.environ.get("YT_COOKIES_FROM_BROWSER"))
    parser.add_argument("--ckpt", type=Path, default=ROOT / "artifacts" / "release" / "cqt_resnet_p_db_only_8s_v0.5.0.pt")
    parser.add_argument("--out-db", type=Path, default=REL_DIR / "live_caught_music_db_v0.5.0.lcvdb.npz")
    parser.add_argument("--source-cqt-cache", type=Path, default=ROOT / "data" / "cqt_cache_sources")
    args = parser.parse_args()

    cat = SongCatalog.load(ROOT / "catalog" / "works.jsonl")
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(torch.load(args.ckpt, map_location="cuda", weights_only=True))

    db = ExternalVectorDB(embed_dim=128)
    gpu_lock = threading.Lock()
    seen_local: set[tuple[str, str]] = set()
    t0 = time.perf_counter()

    def _add_local(uid: str, p: Path):
        if not p.exists():
            return
        key = (uid, str(p.resolve()))
        if key in seen_local:
            return
        seen_local.add(key)
        cqt = load_or_compute_cqt(p, fe, CACHE_DIR)
        if cqt.shape[1] < 200:
            return
        s2 = extract_multisignal(cqt)
        e, o = encode_cqt_gpu(model, fe, cqt, window_s=8.0, hop_s=2.0)
        db.add_song(uid, e, o, stage2_track=s2)

    # 1. Index any locally cached Original / Karaoke MR arrangements (Stage-1 + Stage-2, no live audio)
    for sub_dir, keys in [
        (ROOT / "data" / "audio" / "originals", ("original_path",)),
        (ROOT / "data" / "audio" / "mr", ("original_path", "mr_path")),
    ]:
        if sub_dir.exists():
            for pm in sorted(sub_dir.glob("*.jsonl")):
                for l in pm.read_text(encoding="utf-8").splitlines():
                    if l.strip() and (x := json.loads(l)):
                        for k in keys:
                            if k in x:
                                _add_local(x["song_id"], ROOT / x[k])

    for sub in ("orig", "mr"):
        d = ROOT / "data/audio/wild_eval" / sub
        if d.exists():
            for f in sorted(d.glob("*.opus")):
                _add_local(f.stem, f)

    print(
        f"Indexed {len(db._song_ids)} local songs ({len(db._s2_tracks)} arrangements w/ Stage-2) "
        f"in {time.perf_counter()-t0:.1f}s",
        flush=True,
    )

    # 2. Stream-embed-and-delete all 778 resolved URLs from catalog/sources.jsonl!
    sources = [json.loads(l) for l in SOURCES_PATH.read_text(encoding="utf-8").splitlines() if l.strip()]
    print(f"Stream-indexing {len(sources)} URLs from catalog/sources.jsonl (workers={args.workers}, zero blobs kept)...", flush=True)

    t1 = time.perf_counter()
    ok = 0
    with tempfile.TemporaryDirectory(prefix="lc_v030_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _proc(i_rec: tuple[int, dict]) -> bool:
            idx_i, rec = i_rec
            url = rec["url"]
            cp = args.source_cqt_cache / f"{hashlib.sha1(url.encode('utf-8')).hexdigest()[:20]}.npy"
            cqt = None
            if cp.exists():
                try:
                    cqt = np.load(cp).astype(np.float32)
                except Exception:
                    cqt = None
            if cqt is None:
                p = yt_fetch_url(url, tmp_dir, f"s_{idx_i:04d}", args.cookies_from_browser)
                if p is None:
                    return False
                try:
                    aud = decode_audio_16k_mono(p, sample_rate=16_000)
                    cqt = fe.log_cqt(aud, cmvn=False)
                except Exception:
                    return False
                finally:
                    p.unlink(missing_ok=True)
            if cqt.shape[1] < 200:
                return False
            try:
                s2 = extract_multisignal(cqt)
                with gpu_lock:
                    e, o = encode_cqt_gpu(model, fe, cqt, window_s=8.0, hop_s=2.0)
                    db.add_song(rec["song_id"], e, o, stage2_track=s2)
                return True
            except Exception:
                return False

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_proc, ir) for ir in enumerate(sources)]
            for done_i, fut in enumerate(as_completed(futs), start=1):
                if fut.result():
                    ok += 1
                if done_i % 50 == 0 or done_i == len(sources):
                    print(f"  progress {done_i:3d}/{len(sources)} ({(time.perf_counter()-t1)/60:.1f}m) | ok={ok}", flush=True)

    out_db = args.out_db
    db_bytes = db.save(out_db)
    if out_db == REL_DIR / "live_caught_music_db_v0.3.0.lcvdb.npz":
        shutil.copy2(ROOT / "catalog" / "works.jsonl", REL_DIR / "catalog_works_v0.3.0.jsonl")
        shutil.copy2(SOURCES_PATH, REL_DIR / "catalog_sources_v0.3.0.jsonl")
    print(
        f"\nDone! Saved {out_db.name} ({db_bytes/1024/1024:.2f} MB)\n"
        f"  Unique UUIDv4 songs: {len(db._song_ids)} | Total arrangements with Stage-2: {len(db._s2_tracks)} (100% uniform!)"
    )


if __name__ == "__main__":
    main()
