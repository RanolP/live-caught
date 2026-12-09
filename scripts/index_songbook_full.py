"""Resolve Original + TJ/KY Karaoke MR URLs ("how to get"), embed into External INT8 UUIDv4
Music Vector DB on GPU, and immediately delete temporary audio blobs!

Saves:
  - `artifacts/release/live_caught_music_db_v0.2.0.lcvdb.npz` (INT8 vector indices only)
  - `artifacts/release/catalog_works_v0.2.0.jsonl` (canonical UUIDv4 song table)
  - `catalog/sources.jsonl` ("how to get" URL recipes per UUIDv4, zero audio blobs)

Usage:
  YT_COOKIES_FROM_BROWSER="firefox:/path/to/profile" uv run python scripts/index_songbook_full.py
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor, as_completed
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

from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.signals import extract_multisignal
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
REL_DIR = ROOT / "artifacts" / "release"
SOURCES_PATH = ROOT / "catalog" / "sources.jsonl"


def yt_fetch_temp_audio(
    query: str,
    tmp_dir: Path,
    stem: str,
    cookies_from_browser: str | None,
) -> tuple[str, Path] | None:
    """Download temporary audio to tmp_dir and return (youtube_url, local_path), or None."""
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
        "0.25",
        "--match-filter",
        "duration >= 75 & duration <= 450",
        "-f",
        "bestaudio[ext=webm]/bestaudio/best",
        "-x",
        "--audio-format",
        "opus",
        "--audio-quality",
        "64K",
        "--print",
        "after_move:%(webpage_url)s\t%(filepath)s",
        "-o",
        out_tmpl,
    ]
    if cookies_from_browser:
        cmd += ["--cookies-from-browser", cookies_from_browser]
    cmd.append(f"ytsearch1:{query}")
    try:
        proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=90)
    except Exception:
        return None
    for line in proc.stdout.splitlines():
        if "\t" in line:
            url, fpath = line.strip().split("\t", 1)
            p = Path(fpath)
            if p.exists() and p.stat().st_size > 10_000:
                return url, p
    return None


@torch.no_grad()
def encode_cqt_gpu(
    model: torch.nn.Module,
    fe: LogFreqFrontend,
    cqt: np.ndarray,
    window_s: float = 8.0,
    hop_s: float = 2.0,
) -> tuple[np.ndarray, np.ndarray]:
    shingles, offsets = fe.slice_shingles(cqt, window_s=window_s, hop_s=hop_s)
    m = shingles.mean(axis=(1, 2), keepdims=True)
    sd = shingles.std(axis=(1, 2), keepdims=True) + 1e-4
    shingles = ((shingles - m) / sd)[:, None, :, :]
    x = torch.from_numpy(shingles).cuda()
    with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
        z = model(x)
    return z.float().cpu().numpy(), offsets


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--songbook", type=Path, default=ROOT / "data" / "songbook_parsed.jsonl")
    parser.add_argument("--base-db", type=Path, default=REL_DIR / "live_caught_music_db_v0.1.0.lcvdb.npz")
    parser.add_argument("--out-db", type=Path, default=REL_DIR / "live_caught_music_db_v0.2.0.lcvdb.npz")
    parser.add_argument("--ckpt", type=Path, default=ROOT / "artifacts" / "cqt_resnet_p_univ_8s.pt")
    parser.add_argument("--workers", type=int, default=6)
    parser.add_argument("--cookies-from-browser", type=str, default=os.environ.get("YT_COOKIES_FROM_BROWSER"))
    args = parser.parse_args()

    items = [json.loads(l) for l in args.songbook.read_text(encoding="utf-8").splitlines() if l.strip()]
    base_db = ExternalVectorDB.load(args.base_db)
    existing_uuids = set(base_db._song_ids)

    # Load any existing source recipes so script is resumable
    existing_sources: dict[tuple[str, str], dict] = {}
    if SOURCES_PATH.exists():
        for l in SOURCES_PATH.read_text(encoding="utf-8").splitlines():
            if l.strip():
                obj = json.loads(l)
                existing_sources[(obj["song_id"], obj["kind"])] = obj

    dedup: dict[str, dict] = {}
    for x in items:
        if x["song_id"] not in existing_uuids:
            dedup.setdefault(x["song_id"], x)
    todo = list(dedup.values())

    print(
        f"Streaming index for {len(todo)} missing songbook works (Original + TJ/KY MR, workers={args.workers}) — "
        f"storing ONLY INT8 vectors + 'how to get' URLs (deleting temp audio blobs immediately)...",
        flush=True,
    )

    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    model.load_state_dict(torch.load(args.ckpt, map_location="cuda", weights_only=True))
    gpu_lock = threading.Lock()

    def _process_one_source(uid: str, kind: str, queries: list[str], tmp_dir: Path) -> bool:
        res = None
        for q in queries:
            res = yt_fetch_temp_audio(q, tmp_dir, f"{uid}_{kind}", args.cookies_from_browser)
            if res is not None:
                break
        if res is None:
            return False
        url, audio_path = res
        try:
            aud = decode_audio_16k_mono(audio_path, sample_rate=16_000)
            cqt = fe.log_cqt(aud, cmvn=False)
            if cqt.shape[1] < 200:
                return False
            s2_track = extract_multisignal(cqt)
            with gpu_lock:
                e, o = encode_cqt_gpu(model, fe, cqt, window_s=8.0, hop_s=2.0)
                base_db.add_song(uid, e, o, stage2_track=s2_track)
                existing_sources[(uid, kind)] = {"song_id": uid, "kind": kind, "url": url}
            return True
        except Exception:
            return False
        finally:
            # Always delete the raw audio blob immediately after embedding!
            audio_path.unlink(missing_ok=True)

    t0 = time.perf_counter()
    ok_orig, ok_mr, ok_any = 0, 0, 0

    with tempfile.TemporaryDirectory(prefix="lc_stream_idx_") as tmp_str:
        tmp_dir = Path(tmp_str)

        def _work(item: dict) -> tuple[bool, bool]:
            uid = item["song_id"]
            title = item["title"]
            artist = item.get("artist") or ""
            got_o = _process_one_source(uid, "original", [f"{artist} {title} official".strip()], tmp_dir)
            got_m = _process_one_source(
                uid,
                "karaoke_mr",
                [f"{artist} {title} TJ 노래방".strip(), f"{artist} {title} 금영 노래방 MR".strip()],
                tmp_dir,
            )
            return got_o, got_m

        with ThreadPoolExecutor(max_workers=args.workers) as ex:
            futs = [ex.submit(_work, it) for it in todo]
            for idx_i, fut in enumerate(as_completed(futs), start=1):
                got_o, got_m = fut.result()
                if got_o:
                    ok_orig += 1
                if got_m:
                    ok_mr += 1
                if got_o or got_m:
                    ok_any += 1
                if idx_i % 25 == 0 or idx_i == len(todo):
                    elapsed = time.perf_counter() - t0
                    print(
                        f"  progress {idx_i:3d}/{len(todo)} ({elapsed/60:.1f}m) | "
                        f"indexed={ok_any} orig={ok_orig} mr={ok_mr}",
                        flush=True,
                    )

    # Save INT8 Vector DB, updated catalog, and "how to get" source recipes (zero audio blobs!)
    db_bytes = base_db.save(args.out_db)
    shutil.copy2(ROOT / "catalog" / "works.jsonl", REL_DIR / "catalog_works_v0.2.0.jsonl")
    SOURCES_PATH.parent.mkdir(parents=True, exist_ok=True)
    with open(SOURCES_PATH, "w", encoding="utf-8") as f:
        for rec in sorted(existing_sources.values(), key=lambda r: (r["song_id"], r["kind"])):
            f.write(json.dumps(rec, ensure_ascii=False) + "\n")
    shutil.copy2(SOURCES_PATH, REL_DIR / "catalog_sources_v0.2.0.jsonl")

    all_sb_uuids = {x["song_id"] for x in items}
    covered_sb = len(all_sb_uuids & set(base_db._song_ids))
    print(
        f"\nDone in {(time.perf_counter()-t0)/60:.1f}m! Zero raw audio blobs retained.\n"
        f"  Music DB: {args.out_db.name} ({db_bytes/1024/1024:.2f} MB)\n"
        f"  Total unique UUIDv4 songs in DB: {len(base_db._song_ids)}\n"
        f"  Songbook coverage: {covered_sb}/{len(all_sb_uuids)} ({covered_sb/len(all_sb_uuids)*100:.1f}%)\n"
        f"  'How to get' source recipes saved: {len(existing_sources)} -> {SOURCES_PATH}"
    )


if __name__ == "__main__":
    main()
