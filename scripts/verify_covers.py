"""Melody check of the accompanied covers (data/covers) with the a cappella verifier; Gate 2 needs it, since the labels are search titles.

Scores go to artifacts/covers-verify/match.jsonl, resumable. References are shared with artifacts/acappella-verify.
  nice -n 19 taskset -c 12-23 uv run --with numba python scripts/verify_covers.py
"""
import json
from concurrent.futures import ProcessPoolExecutor

import verify_acappella as V
from eval_exclusions import frozen_exclusions

OUT, COV, WORKERS = V.ROOT / "artifacts/covers-verify", V.ROOT / "data/covers", 6


def main():
    (OUT / "cov").mkdir(parents=True, exist_ok=True)
    for n in ("voc", "orig", "refs.json"):
        if not (OUT / n).exists():
            (OUT / n).symlink_to(V.OUT / n)
    V.OUT = OUT  # inherited by the forked workers
    held = set(frozen_exclusions()["work_ids"])
    man = [r for r in V.rows(COV / "manifest.jsonl") if r["work_id"] not in held]
    log = OUT / "match.jsonl"
    done = {r["video_id"] for r in V.rows(log)} if log.exists() else set()
    todo = [r for r in man if r["video_id"] not in done]
    with ProcessPoolExecutor(WORKERS) as ex, open(log, "a") as sink:
        for o in ex.map(V.features, [(COV / f"audio/{r['video_id']}.opus", OUT / f"cov/{r['video_id']}.npz") for r in todo]):
            if o:
                print("FAILED", o, flush=True)
        todo = [r for r in todo if (OUT / f"cov/{r['video_id']}.npz").exists()]
        print(len(todo), "files to match", flush=True)
        for i, o in enumerate(ex.map(V.match, todo), 1):
            sink.write(json.dumps(o) + "\n"); sink.flush()
            if i % 200 == 0:
                print(i, "/", len(todo), flush=True)
    print("done", flush=True)


main()
