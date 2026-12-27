"""Gate 0: how many Original-MR anchors survive the Wiener quality gate (docs/encoder-training-plan.md, "Data").

The plan's gate (residual ratio >= 0.25 in bins 36..96, >= 40% tonal frames) also passes when subtraction removes
nothing, so each anchor is scored again with the MR shifted by 3.7 s as a control, and the share of the original's
bass power (bins 0..36, below the vocal range) that survives is reported: a working subtraction leaves little.
Usage: uv run python scripts/unaccompanied_yield.py
"""
import json
import os
import sys
from collections import defaultdict
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

os.environ.setdefault("OPENBLAS_NUM_THREADS", "1")
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from eval_exclusions import assert_clean
from eval_exclusions import frozen_exclusions
from live_caught.dbbuild import source_key

BANK = ROOT / "data/cqt_bank"
W, FPS, SHIFT = 200, 25, 92
EDGE = 30 * FPS
ALPHA, BETA, GAMMA = 1.4, 1.5, 0.85  # midpoints of the plan's training-time ranges
TONAL_DB = 10.0  # a frame is tonal when its peak bin is this far above the median bin; the plan leaves this open


def score(O: np.ndarray, M: np.ndarray, gain: np.ndarray) -> tuple[float, float, float]:
    B = gain * M
    R = np.maximum(O - ALPHA * B, 0)
    rb, bb = R**BETA, B**BETA
    V = O * (rb / (rb + bb + 1e-9)) ** GAMMA
    vocal = V[:, 36:97]
    tonal = 10 * np.log10((vocal.max(1) + 1e-3) / (np.median(vocal, 1) + 1e-3)) >= TONAL_DB
    tonal &= vocal.sum(1) > 0.05 * O[:, 36:97].sum(1).mean()
    return vocal.sum() / (O[:, 36:97].sum() + 1e-9), tonal.mean(), V[:, :36].sum() / (O[:, :36].sum() + 1e-9)


def job(pair):
    ko, km, anchors, work, kind = pair
    X = np.load(BANK / "db.npy", mmap_mode="r")
    idx = json.loads((BANK / "db.json").read_text())
    load = lambda k: np.expm1(np.asarray(X[idx[k][0] : sum(idx[k])], np.float32) / 15)
    O, M = load(ko), load(km)
    usable = [(a, b) for a, b in anchors
              if EDGE <= a <= len(O) - EDGE - W and 6 <= b <= len(M) - W - SHIFT - 6]
    if not usable:
        return []
    lo, lm = np.log1p(O[:, :49]), np.log1p(M[:, :49])
    lo, lm = np.diff(lo, axis=0, prepend=lo[:1]), np.diff(lm, axis=0, prepend=lm[:1])
    # anchors sit on a 5-frame grid: refine to one frame on bass onsets, which vocals barely touch
    fine = [(a, b + max(range(-6, 7), key=lambda d: float((lo[a : a + W] * lm[b + d : b + d + W]).sum())))
            for a, b in usable]
    oi = np.concatenate([np.arange(a, a + W) for a, _ in fine])
    mi = np.concatenate([np.arange(b, b + W) for _, b in fine])
    ratio = (O[oi] + 1e-2) / (M[mi] + 1e-2)
    gain = np.where(np.arange(144) <= 48, np.median(ratio, 0), np.quantile(ratio, 0.3, 0)).astype(np.float32)
    return [(work, kind, *score(O[a : a + W], M[b : b + W], gain),
             *score(O[a : a + W], M[b + SHIFT : b + SHIFT + W], gain)) for a, b in fine]


def main() -> None:
    role = {}
    for line in open(ROOT / "artifacts/cycle2/db/works.jsonl"):
        w = json.loads(line)
        for r, u in (w.get("sources") or {}).items():
            role[source_key(u)] = (r, w["id"])
    frozen = frozen_exclusions()
    bad_w, bad_k = set(frozen["work_ids"]), set(frozen["source_keys"])
    jobs, dropped = [], defaultdict(int)
    for a, b, anchors, semi in json.loads((BANK / "pairs.json").read_text()):
        (ra, wa), (rb, _) = role[a], role[b]
        if ra.startswith("karaoke"):
            a, b, ra, rb = b, a, rb, ra
            anchors = [(y, x) for x, y in anchors]
        if wa in bad_w or a in bad_k or b in bad_k:
            dropped["eval overlap"] += 1
        elif ra.startswith("karaoke") or not rb.startswith("karaoke"):
            dropped["not original+MR"] += 1
        elif semi:
            dropped["key differs"] += 1
        else:
            jobs.append((a, b, anchors, wa, rb.removesuffix("_2")))
    assert_clean([j[3] for j in jobs], [k for j in jobs for k in j[:2]])
    print(f"{len(jobs)} pairs, {len({j[3] for j in jobs})} works, {sum(len(j[2]) for j in jobs)} anchors; dropped {dict(dropped)}")
    with ProcessPoolExecutor(8) as ex:
        rows = [r for rs in ex.map(job, jobs) for r in rs]
    works, kinds = np.array([r[0] for r in rows]), np.array([r[1] for r in rows])
    x = np.array([r[2:] for r in rows])
    ok = (x[:, 0] >= 0.25) & (x[:, 1] >= 0.4)
    ctl = (x[:, 3] >= 0.25) & (x[:, 4] >= 0.4)
    print("kind | scored | pass gate | works | pass with MR shifted | bass left (median) | bass left, shifted | pass & bass left<=0.3 | works")
    for k in ["all", *sorted(set(kinds))]:
        m = np.ones(len(x), bool) if k == "all" else kinds == k
        strict = m & ok & (x[:, 2] <= 0.3)
        print(f"{k} | {m.sum()} | {(m & ok).sum()} | {len(set(works[m & ok]))} | {(m & ctl).sum()} | {np.median(x[m, 2]):.2f} | "
              f"{np.median(x[m, 5]):.2f} | {strict.sum()} | {len(set(works[strict]))}")
    print("vocal-band residual ratio, median: aligned", f"{np.median(x[:, 0]):.2f}", "shifted", f"{np.median(x[:, 3]):.2f}")


if __name__ == "__main__":
    main()
