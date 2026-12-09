"""Run v0.3.0 Stage-1 + Stage-2 + Stage-3 Bidirectional Slope-1 detection across a
continuous live singing stream and export `artifacts/demo/timeline_data.json` for the
interactive demo webpage.
"""

from __future__ import annotations

from dataclasses import asdict
import json
import os
from pathlib import Path
import subprocess
import tempfile
import time

import numpy as np
import torch

from live_caught.catalog import SongCatalog
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import CQTResNetPrecision
from live_caught.retrieval import encode_cqt_shingles, get_stage1_top_candidates
from live_caught.signals import extract_multisignal
from live_caught.tracking import Stage3StreamTracker, finalize_stream_segments
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[1]
DEMO_DIR = ROOT / "artifacts" / "demo"


def fetch_segment(video_id: str, end_s: int, tmp_dir: Path, cookies: str | None) -> Path:
    out_tmpl = str(tmp_dir / f"{video_id}.%(ext)s")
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
        "-f",
        "bestaudio[ext=webm]/bestaudio/best",
        "-x",
        "--audio-format",
        "opus",
        "--audio-quality",
        "64K",
        "--download-sections",
        f"*0-{end_s}",
        "--force-keyframes-at-cuts",
        "--print",
        "after_move:%(filepath)s",
        "-o",
        out_tmpl,
    ]
    if cookies:
        cmd += ["--cookies-from-browser", cookies]
    cmd.append(f"https://www.youtube.com/watch?v={video_id}")
    proc = subprocess.run(cmd, capture_output=True, text=True, check=True, timeout=180)
    for line in proc.stdout.splitlines():
        p = Path(line.strip())
        if p.exists():
            return p
    raise RuntimeError("Failed to download demo stream segment")


def main() -> None:
    video_id = os.environ["DEMO_VIDEO_ID"]
    start_s = int(os.environ.get("DEMO_START_S", "0"))
    end_s = int(os.environ.get("DEMO_END_S", "1920"))
    local_video = os.environ.get("DEMO_LOCAL_VIDEO")
    cookies = os.environ.get("YT_COOKIES_FROM_BROWSER")

    DEMO_DIR.mkdir(parents=True, exist_ok=True)
    cat = SongCatalog.load(ROOT / "catalog" / "works.jsonl")
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    model = CQTResNetPrecision(base_c=32).cuda().eval()
    ckpt_path = Path(os.environ.get("LIVE_CAUGHT_CKPT", str(ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.5.0.pt")))
    db_path = Path(os.environ.get("LIVE_CAUGHT_DB", str(ROOT / "artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz")))
    model.load_state_dict(torch.load(ckpt_path, map_location="cuda", weights_only=True))

    db = ExternalVectorDB.load(db_path)
    idx = db.to_shingle_index(cat)
    E = idx.embeddings
    uuid_to_aids: dict[str, list[int]] = {}
    for sid_i, aid_i in set(zip(idx.song_ids.tolist(), idx.arrangement_ids.tolist())):
        uuid_to_aids.setdefault(idx.idx_to_canonical_id[sid_i], []).append(aid_i)

    rng = np.random.default_rng(0)
    sub = torch.from_numpy(E[rng.choice(len(E), 2000, replace=False)]).cuda()
    E_gpu = torch.from_numpy(E).cuda()
    ref_hub = np.concatenate(
        [torch.topk(E_gpu[i : i + 16384] @ sub.T, k=20, dim=1).values.mean(dim=1).cpu().numpy() for i in range(0, len(E), 16384)]
    )

    t0 = time.perf_counter()
    if local_video and Path(local_video).exists():
        print(f"Decoding local demo video {local_video}...", flush=True)
        aud = decode_audio_16k_mono(Path(local_video), sample_rate=16_000)
    else:
        print(f"Fetching {start_s}-{end_s}s stream audio for {video_id} into temp dir...", flush=True)
        with tempfile.TemporaryDirectory(prefix="lc_demo_") as tmp_str:
            p = fetch_segment(video_id, end_s, Path(tmp_str), cookies)
            aud = decode_audio_16k_mono(p, sample_rate=16_000)
            p.unlink(missing_ok=True)

    actual_dur_s = len(aud) / 16_000.0
    print(f"Decoded {actual_dur_s:.1f}s in {time.perf_counter()-t0:.1f}s. Computing log-CQT & running v0.3.0 detector...", flush=True)
    full_cqt = fe.log_cqt(aud, cmvn=False)  # (144, T_25fps)

    step_s = 4.0
    ctx_s = 16.0
    fps = 25.0
    ctx_f = int(ctx_s * fps)
    step_f = int(step_s * fps)

    tracker = Stage3StreamTracker(db=db, uuid_to_aids=uuid_to_aids, catalog=cat)
    observations = []
    t1 = time.perf_counter()
    for start_f in range(0, max(1, full_cqt.shape[1] - ctx_f + 1), step_f):
        seg = full_cqt[:, start_f : start_f + ctx_f]
        t_start = start_f / fps
        t_end = (start_f + ctx_f) / fps
        qe, qo = encode_cqt_shingles(model, fe, seg, window_s=8.0, hop_s=2.0)
        cands = get_stage1_top_candidates(idx, ref_hub, qe, qo, top_k=6)
        q_sig = extract_multisignal(seg)
        observations.append(tracker.step(t_start, t_end, q_sig, cands))

    print(f"Analyzed {len(observations)} windows across {actual_dur_s/60:.1f}m in {time.perf_counter()-t1:.1f}s!", flush=True)

    segments = finalize_stream_segments(
        observations=observations,
        db=db,
        uuid_to_aids=uuid_to_aids,
        catalog=cat,
        full_cqt=full_cqt,
        fps=fps,
        ctx_s=ctx_s,
    )

    out = {
        "video_id": video_id,
        "duration_s": round(actual_dur_s, 1),
        "db_songs": len(db._song_ids),
        "db_arrangements": len(db._s2_tracks),
        "segments": [asdict(seg) for seg in segments],
        "curve": [
            {
                "t": obs.t,
                "score": obs.score,
                "peak_z": obs.peak_z,
                "song_id": obs.song_id if obs.detected else None,
                "title": obs.title if obs.detected else None,
            }
            for obs in observations
        ],
    }
    out_path = DEMO_DIR / "timeline_data.json"
    out_path.write_text(json.dumps(out, ensure_ascii=False, indent=2), encoding="utf-8")
    print(f"\nDetected {len(segments)} song sections in {actual_dur_s/60:.1f}m:")
    for seg in segments:
        m1, s1 = divmod(int(seg.start_s), 60)
        m2, s2 = divmod(int(seg.end_s), 60)
        print(
            f"  {m1:02d}:{s1:02d} - {m2:02d}:{s2:02d} ({seg.duration_s:5.0f}s) | "
            f"{seg.title} - {seg.artist} | take={seg.take} | key={seg.semitone:+d}st | "
            f"peak_z={seg.peak_z_max:.2f} | score={seg.score_mean:.3f}"
        )


if __name__ == "__main__":
    main()
