"""LiveSingRangeEval core: ground-truth ranges, model timelines, the three scoring axes, and the setlist proposer.

Spec: docs/live-sing-range-eval.md. Pure numpy/stdlib so it can be tested without the model.

Labels: a song_id (catalog UUID), UNKNOWN ("Unknown Song") or NOT_SINGING ("Not Singing").
Time is in seconds.  Evaluation only; never used for training.
"""

from __future__ import annotations

import json
import statistics
from dataclasses import dataclass
from pathlib import Path

import numpy as np

UNKNOWN = "Unknown Song"
NOT_SINGING = "Not Singing"
CLASSES = ("song", UNKNOWN, NOT_SINGING)
GRID_S = 0.1  # resolution of the seconds-based confusion (GT is stored at 0.1 s)
SING_THRESHOLD = 0.5
STEP_SHIFT_S = 3.0  # step t (hop 2 s) scores the 8 s window [t, t+8]; attribute it to its centre cell [t+3, t+5)
HOP_S = 2.0
SINGING_DEV_STREAMER_BLOCKLIST = ("두간", "레드")  # test-only streamers; never in dev


def label_class(label: str | None) -> str:
    if label is None or label == NOT_SINGING:
        return NOT_SINGING
    return UNKNOWN if label == UNKNOWN else "song"


@dataclass
class Range:
    start: float
    end: float
    label: str


# ---------------------------------------------------------------- ground truth


def load_gt(path: Path) -> dict:
    gt = json.loads(Path(path).read_text(encoding="utf-8"))
    for r in gt["ranges"]:
        if not (r["end"] > r["start"] >= 0):
            raise ValueError(f"{path}: bad range {r}")
    gt["ranges"].sort(key=lambda r: r["start"])
    for a, b in zip(gt["ranges"], gt["ranges"][1:]):
        if b["start"] < a["end"] - 1e-6:
            raise ValueError(f"{path}: overlapping ranges {a} / {b}")
    if gt.get("split") == "dev" and any(s in str(gt.get("streamer", "")) for s in SINGING_DEV_STREAMER_BLOCKLIST):
        raise ValueError(f"{path}: test-only streamer in dev split")
    return gt


def gt_ranges(gt: dict, db_song_ids: set[str] | None = None, key: str = "") -> list[Range]:
    """Ranges as (start,end,label); key='proposed_' reads the proposer's times instead.

    With db_song_ids, a song_id that the DB under test does not contain is scored as Unknown Song
    ("singing a song that is not in the DB" is DB-relative).
    """
    out = []
    for r in gt["ranges"]:
        lab = r["label"]
        if db_song_ids is not None and label_class(lab) == "song" and lab not in db_song_ids:
            lab = UNKNOWN
        out.append(Range(r[f"{key}start"], r[f"{key}end"], lab))
    return out


def fill_gaps(rs: list[Range], dur: float) -> list[Range]:
    """Cover [0, dur) completely; uncovered time is Not Singing."""
    out, t = [], 0.0
    for r in sorted(rs, key=lambda x: x.start):
        if r.start > t + 1e-6:
            out.append(Range(t, r.start, NOT_SINGING))
        out.append(r)
        t = max(t, r.end)
    if dur > t + 1e-6:
        out.append(Range(t, dur, NOT_SINGING))
    return out


def merge_adjacent(rs: list[Range]) -> list[Range]:
    out: list[Range] = []
    for r in rs:
        if out and out[-1].label == r.label and abs(out[-1].end - r.start) < 1e-6:
            out[-1] = Range(out[-1].start, r.end, r.label)
        else:
            out.append(Range(r.start, r.end, r.label))
    return out


# ---------------------------------------------------------------- model timeline


def step_states(tl: dict) -> list[Range]:
    """Per-step Unknown/Not Singing state from the singing probability p (centre-shifted cells)."""
    out = []
    for i, st in enumerate(tl["steps"]):
        a = st["t"] + STEP_SHIFT_S
        out.append(Range(a, a + HOP_S, UNKNOWN if st.get("p", 0.0) >= SING_THRESHOLD else NOT_SINGING))
    return out


def final_timeline(tl: dict, dur: float, min_state_s: float = 10.0) -> list[Range]:
    """Final timeline: song segments, and elsewhere the p state; short state ranges are folded into the larger
    neighbour (min_state_s; 0 = off). The public page draws this result (scripts/export_site_timelines.py)."""
    segs = sorted(tl["segments"], key=lambda s: s["start_s"])
    songs = [Range(s["start_s"], min(s["end_s"], dur), s["song_id"]) for s in segs]
    states: list[Range] = []
    for c in step_states(tl):
        a, b = max(0.0, c.start), min(c.end, dur)
        if b <= a:
            continue
        # cut the cell by song segments
        cur = a
        for s in songs:
            if s.end <= cur or s.start >= b:
                continue
            if s.start > cur:
                states.append(Range(cur, s.start, c.label))
            cur = max(cur, s.end)
        if cur < b:
            states.append(Range(cur, b, c.label))
    rs = merge_adjacent(sorted(songs + states, key=lambda r: r.start))
    if min_state_s > 0:
        rs = _fold_states(rs, min_state_s)
    return fill_gaps(rs, dur)


def _fold_states(rs: list[Range], min_s: float) -> list[Range]:
    rs = list(rs)
    changed = True
    while changed:
        changed = False
        for i, r in enumerate(rs):
            if label_class(r.label) == "song" or r.end - r.start >= min_s:
                continue
            nb = [x for x in (rs[i - 1] if i > 0 else None, rs[i + 1] if i + 1 < len(rs) else None) if x and label_class(x.label) != "song"]
            if nb:
                tgt = max(nb, key=lambda x: x.end - x.start)
                tgt.start, tgt.end = min(tgt.start, r.start), max(tgt.end, r.end)
            rs.pop(i)
            rs = merge_adjacent(rs)
            changed = True
            break
    return rs


def synth_timeline_from_gt(rs: list[Range], dur: float) -> dict:
    """A perfect model output for the scorer's self-agreement check."""
    steps = []
    n = int(dur // HOP_S)
    for i in range(n):
        t = i * HOP_S
        mid = t + STEP_SHIFT_S + HOP_S / 2
        lab = next((r.label for r in rs if r.start <= mid < r.end), NOT_SINGING)
        steps.append({"t": t, "p": 0.0 if lab == NOT_SINGING else 1.0})
    segs = [{"start_s": r.start, "end_s": r.end, "song_id": r.label} for r in rs if label_class(r.label) == "song"]
    live = [{"t": r.start, "s": r.label} for r in rs if label_class(r.label) == "song"]
    return {"steps": steps, "segments": segs, "live": live, "cost": None}


# ---------------------------------------------------------------- axis 1: trustness


def _grid_labels(rs: list[Range], n: int) -> np.ndarray:
    arr = np.full(n, NOT_SINGING, dtype=object)
    for r in rs:
        arr[int(round(r.start / GRID_S)) : int(round(r.end / GRID_S))] = r.label
    return arr


def confusion(gt: list[Range], pred: list[Range], dur: float) -> dict:
    """Seconds-based 3x3 confusion on a 0.1 s grid. song row: `song` = right id, `song_wrong_id` = wrong id
    (counted separately and not in the song column)."""
    n = int(round(dur / GRID_S))
    g, p = _grid_labels(gt, n), _grid_labels(pred, n)
    cells = {(a, b): 0.0 for a in CLASSES for b in CLASSES}
    wrong = 0.0
    gc = np.array([label_class(x) for x in g])
    pc = np.array([label_class(x) for x in p])
    for a in CLASSES:
        for b in CLASSES:
            m = (gc == a) & (pc == b)
            if a == "song" and b == "song":
                ok = m & (g == p)
                cells[(a, b)] = ok.sum() * GRID_S
                wrong = (m & ~ok).sum() * GRID_S
            else:
                cells[(a, b)] = m.sum() * GRID_S
    return {"cells": cells, "wrong_id": wrong}


def confusion_ranges(gt: list[Range], pred: list[Range]) -> dict:
    """Range-based 3x3: each true range is assigned the predicted label that covers most of it."""
    cells = {(a, b): 0 for a in CLASSES for b in CLASSES}
    wrong = 0
    for r in gt:
        cover: dict[str, float] = {}
        for q in pred:
            ov = min(r.end, q.end) - max(r.start, q.start)
            if ov > 0:
                cover[q.label] = cover.get(q.label, 0.0) + ov
        top = max(cover, key=cover.get) if cover else NOT_SINGING
        a, b = label_class(r.label), label_class(top)
        if a == "song" and b == "song":
            if top == r.label:
                cells[(a, b)] += 1
            else:
                wrong += 1
        else:
            cells[(a, b)] += 1
    return {"cells": cells, "wrong_id": wrong}


def add_conf(a: dict, b: dict) -> dict:
    return {"cells": {k: a["cells"][k] + b["cells"][k] for k in a["cells"]}, "wrong_id": a["wrong_id"] + b["wrong_id"]}


def empty_conf(zero=0.0) -> dict:
    return {"cells": {(a, b): zero for a in CLASSES for b in CLASSES}, "wrong_id": zero}


# ---------------------------------------------------------------- axis 2: range robustness


def boundary_stats(gt: list[Range], pred: list[Range]) -> dict:
    """Per true Unknown/Song range: start/end error of the predicted extent carrying the same label, plus
    fragmentation.  pieces = predicted pieces (merged, same label) overlapping the range with the right label;
    flips = label transitions among all predicted pieces inside the range."""
    pred = merge_adjacent(pred)
    errs_s, errs_e, pieces, flips, missed = [], [], [], [], 0
    per_range = []
    for r in gt:
        if label_class(r.label) == NOT_SINGING:
            continue
        ov = [q for q in pred if min(r.end, q.end) - max(r.start, q.start) > 0]
        same = [q for q in ov if q.label == r.label]
        flips.append(max(0, len(ov) - 1))
        pieces.append(len(same))
        if not same:
            missed += 1
            per_range.append((r, None, None))
            continue
        es, ee = same[0].start - r.start, same[-1].end - r.end
        errs_s.append(es)
        errs_e.append(ee)
        per_range.append((r, es, ee))
    return {"start_err": errs_s, "end_err": errs_e, "pieces": pieces, "flips": flips, "unmatched": missed, "n": len(pieces)}


def subsecond_share(errs: list[float]) -> float | None:
    a = np.abs(np.asarray(errs, dtype=float))
    return float((a < 1.0).mean()) if len(a) else None


# ---------------------------------------------------------------- axis 3: computation / latency


def detection_latencies(gt: list[Range], live: list[dict] | None) -> dict | None:
    """Seconds from a true song range's start to the first correct live label (emit time t >= start, within the
    range).  live = [{t: emit time (audio up to t only), s: song_id|None}].  A correct label already live at the
    start gives 0.  Returns None if the timeline has no live labels."""
    if live is None:
        return None
    live = sorted(live, key=lambda x: x["t"])  # steps come in window-start order, and windows are 8, 16 or 24 s long
    ts = np.array([x["t"] for x in live], dtype=float)
    lat, missed = [], 0
    for r in gt:
        if label_class(r.label) != "song":
            continue
        prior = ts < r.start
        j = int(prior.sum()) - 1
        if j >= 0 and live[j]["s"] == r.label:
            lat.append(0.0)
            continue
        hit = next((x["t"] for x in live if r.start <= x["t"] < r.end and x["s"] == r.label), None)
        if hit is None:
            missed += 1
        else:
            lat.append(hit - r.start)
    return {"latency": lat, "missed": missed}


def mean_median(xs: list[float]) -> tuple[float, float] | None:
    xs = [x for x in xs if x is not None]
    return (statistics.fmean(xs), statistics.median(xs)) if xs else None


# ---------------------------------------------------------------- proposer


@dataclass
class SetlistItem:
    index: int
    title: str
    artist: str
    label: str  # song_id or UNKNOWN
    match: str  # matched | unsure | new


def propose_ranges(
    tl: dict,
    labels: list[str],
    dur: float,
    min_song_s: float = 90.0,
    max_song_s: float = 480.0,
    bonus: float = 3.0,
    tau: float = 0.5,
    eps: float = 1e-3,
) -> list[dict]:
    """Place start/end for each setlist song, in the given order (the model never chooses songs).

    Left-right Viterbi over step cells (2 s) with states gap_k (before song k, k=0..N) and song k at offset j
    (j < max_song_s/2, exit allowed once j >= min_song_s/2 - 1).  A gap may be skipped (songs back to back).
    Emissions: +-tau*(logit p - c)/2 for song/gap cells (p = singing probability; c = the quantile matching the
    expected singing share, because the head is badly calibrated on karaoke-style streams), +bonus when the cell lies in a final-timeline segment of that very
    song, -bonus/2 when it lies in a segment of another song (resp. in any segment for a gap).
    Returns [{index,start,end,support}], support = share of the song's cells inside a matching segment.
    """
    T = len(tl["steps"])
    N = len(labels)
    p = np.clip(np.array([s.get("p", 0.5) for s in tl["steps"]], dtype=np.float64), eps, 1 - eps)
    cell_t0 = np.array([s["t"] + STEP_SHIFT_S for s in tl["steps"]])
    cell_mid = cell_t0 + HOP_S / 2
    seg_lab = np.full(T, "", dtype=object)
    for sg in tl["segments"]:
        seg_lab[(cell_mid >= sg["start_s"]) & (cell_mid < sg["end_s"])] = sg["song_id"]
    has_seg = seg_lab != ""
    # p is badly calibrated on karaoke-style streams (89% "singing" on a ~35% singing VOD), so centre its logit at
    # the quantile that matches the expected singing share (setlist length x ~200 s over the VOD length).
    z = np.clip(np.log(p / (1 - p)), -6, 6)
    share = float(np.clip(N * 200.0 / max(dur, 1.0), 0.1, 0.9))
    zc = (z - np.quantile(z, 1 - share)) * tau
    lp, l1p = zc / 2, -zc / 2
    e_gap = l1p - np.where(has_seg, bonus / 2, 0.0)
    e_song = np.zeros((T, N))
    for k, lab in enumerate(labels):
        e_song[:, k] = lp + (np.where(seg_lab == lab, bonus, np.where(has_seg, -bonus / 2, 0.0)) if lab != UNKNOWN else np.where(has_seg, -bonus / 2, 0.0))
    M = int(max_song_s / HOP_S)
    jmin = max(1, int(np.ceil(min_song_s / HOP_S))) - 1
    NEG = -1e18
    G = np.full(N + 1, NEG)
    G[0] = e_gap[0]
    C = np.full((N, M), NEG)
    if N:
        C[0, 0] = e_song[0, 0]
    bG = np.zeros((T, N + 1), dtype=bool)  # True: gap k entered from exit of song k-1 (else self-loop)
    bC0 = np.zeros((T, N), dtype=bool)  # True: song k starts from exit of song k-1 (else from gap k)
    bX = np.zeros((T, max(N, 1)), dtype=np.int16)  # offset j the exit of song k came from
    for t in range(1, T):
        Xj = C[:, jmin:].argmax(axis=1) + jmin if N else np.zeros(0, dtype=int)
        X = C[np.arange(N), Xj] if N else np.zeros(0)
        bX[t - 1, :N] = Xj
        newG = G.copy()
        fromX = np.zeros(N + 1, dtype=bool)
        if N:
            better = X > G[1:]
            newG[1:] = np.where(better, X, G[1:])
            fromX[1:] = better
        bG[t] = fromX
        newC = np.full((N, M), NEG)
        newC[:, 1:] = C[:, :-1]
        if N:
            prevX = np.concatenate([[NEG], X[:-1]])
            st = np.maximum(G[:N], prevX)
            bC0[t] = prevX > G[:N]
            newC[:, 0] = st
        G = newG + e_gap[t]
        C = newC + (e_song[t][:, None] if N else 0)
    # end: gap N, or exit of the last song at the final cell
    if N:
        xj = int(C[N - 1, jmin:].argmax()) + jmin
        endX = C[N - 1, xj]
    else:
        endX, xj = NEG, 0
    state = ("G", N) if G[N] >= endX else ("C", N - 1, xj)
    song_cells: list[list[int]] = [[] for _ in range(N)]
    for t in range(T - 1, -1, -1):
        if state[0] == "C":
            _, k, j = state
            song_cells[k].append(t)
            if t == 0:
                break
            if j > 0:
                state = ("C", k, j - 1)
            elif bC0[t, k]:
                state = ("C", k - 1, int(bX[t - 1, k - 1]))
            else:
                state = ("G", k)
        else:
            _, k = state
            if t == 0:
                break
            if k >= 1 and bG[t, k]:
                state = ("C", k - 1, int(bX[t - 1, k - 1]))
            # else stays in gap k
    out = []
    for k, cells in enumerate(song_cells):
        if not cells:
            continue
        a, b = min(cells), max(cells)
        sup = float((seg_lab[cells] == labels[k]).mean()) if labels[k] != UNKNOWN else None
        out.append({"index": k, "start": round(float(max(0.0, cell_t0[a])), 1), "end": round(float(min(dur, cell_t0[b] + HOP_S)), 1),
                    "support": None if sup is None else round(sup, 2)})
    return out
