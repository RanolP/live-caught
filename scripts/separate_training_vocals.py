"""DeFormer vocals of 60 s of each non-eval Original, as unaccompanied training views (docs/encoder-training-plan.md).

DeFormer is CC-BY-NC 4.0: a model trained on these files ships under a non-commercial license.
Writes data/vocals_deformer/<key>.flac and manifest.jsonl (start_s locates the clip in the Original). Resumes: rows
already in the manifest are skipped. Usage: uv run python scripts/separate_training_vocals.py [--limit N]
"""
import argparse
import json
import os
import subprocess
import sys
import time
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "benchmarks/acappella-sep")]
import run as deformer
from eval_exclusions import assert_clean, frozen_exclusions
from live_caught.dbbuild import opus_path, source_key

OUT = ROOT / "data/vocals_deformer"
CLIP_S, FPS = 60.0, 25


def jobs() -> list[tuple[str, str, float]]:
    frozen = frozen_exclusions()
    bad_w, bad_k = set(frozen["work_ids"]), set(frozen["source_keys"])
    idx = json.loads((ROOT / "data/cqt_bank/db.json").read_text())
    out, used = [], set()
    for line in open(ROOT / "artifacts/cycle2/db/works.jsonl"):
        w = json.loads(line)
        if w["id"] in bad_w:
            continue
        for role, url in (w.get("sources") or {}).items():
            k = source_key(url)
            if role.startswith("karaoke") or k in bad_k or k in used or k not in idx or not opus_path(k).exists():
                continue
            dur = idx[k][1] / FPS
            out.append((w["id"], k, max(0.0, min(0.35 * dur, dur - CLIP_S - 5))))
            used.add(k)
            break
    assert_clean([j[0] for j in out], [j[1] for j in out])
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--limit", type=int)
    a = ap.parse_args()
    OUT.mkdir(parents=True, exist_ok=True)
    man = OUT / "manifest.jsonl"
    done = {json.loads(line)["key"] for line in man.open()} if man.exists() else set()
    todo = [j for j in jobs() if j[1] not in done][: a.limit]
    print(f"{len(done)} done, {len(todo)} to do", flush=True)
    sep = deformer.load_separator(1, deformer.CHUNK_ROWS, True)
    t0, failed = time.time(), 0
    for n, (work, key, start) in enumerate(todo, 1):
        while os.getloadavg()[0] > deformer.MAX_LOAD:
            time.sleep(60)
        wav, tmp = OUT / "current.wav", OUT / "current.flac"
        try:
            r = deformer.separate(sep, opus_path(key), wav, start, CLIP_S)
        except (SystemExit, ValueError) as e:
            failed += 1
            print(f"FAILED {key}: {e!r}", flush=True)
            if failed >= 5:
                raise SystemExit("5 failures, stopping")
            continue
        subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-y", "-i", str(wav), "-sample_fmt", "s16", str(tmp)], check=True)
        tmp.rename(OUT / f"{key.replace(':', '_')}.flac")
        e = r["energy"]
        with man.open("a") as f:
            f.write(json.dumps({"work_id": work, "key": key, "start_s": round(start, 3), "dur_s": round(r["audio_s"], 3),
                                "vocal_share": round(float(e["vocals"].sum() / (e["mix"].sum() + 1e-12)), 4)}) + "\n")
        if n <= 3 or n % 10 == 0:
            print(f"{n}/{len(todo)}  {(time.time() - t0) / n:.0f} s each", flush=True)
    (OUT / "current.wav").unlink(missing_ok=True)
    print(f"finished, {failed} failed", flush=True)


if __name__ == "__main__":
    main()
