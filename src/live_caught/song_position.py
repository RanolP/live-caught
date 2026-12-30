"""Where in the recording the song shown on a live stream is, second by second, from audio heard so far.

The names come from the tracker's `live` list and are not changed here.  A place is the song's zero: the stream time
at which the recording would have started.  Two steps, the same as the browser client's:
  1. every context's recent alignments vote for a zero, so a chorus one context puts on its repetition is outvoted
  2. the last 30 s of band levels are compared with the whole recording (`position.py`), which tells repetitions
     apart; a DB without level rows stops at step 1
Only recent audio counts, so a singer who goes back and repeats a passage is followed.
"""

from __future__ import annotations

from collections.abc import Callable
from dataclasses import dataclass

import numpy as np
import torch
import torch.nn.functional as F

from .position import FPS as ROW_FPS
from .position import level_rows, position_scores
from .tracking import WindowObservation

CQT_FPS = 25
TICK_S = 1.0
TAKE_GAP_S = 20.0  # a song not shown for this long starts a new take
WINDOW_S = 30.0
TOL_S = 1.5  # zeros this close are the same place
MIN_PEAK_Z = 2.2
SETTLE_S = 0.3  # the shown zero follows the median of the votes for its place once it is off by more than this
SWITCH = 1.3  # a voted zero is replaced only by one with this many times its support
CHECK_EVERY_S = 5.0
MARGIN = 0.15  # another place replaces the shown one at once when its levels correlate better by this much
STEADY, STEADY_N = 0.05, 7  # ... or by this much for this many checks in a row
LEAD = 0.05  # a place no alignment named must beat every other place by this much, twice in a row
MIN_OVERLAP, RADIUS, APART = 100, 12, 50  # rows


@dataclass
class _Take:
    song: str
    start: float
    last: float
    zero: float
    aid: int
    moved: float | None = None
    moved_aid: int = -1
    checked: float = -np.inf
    found: float = np.nan
    steady: tuple[float, int] = (np.nan, 0)

    @property
    def shown(self) -> tuple[float, int]:
        return (self.zero, self.aid) if self.moved is None else (self.moved, self.moved_aid)


def _vote(take: _Take | None, song: str, now: float, votes: list[WindowObservation]) -> _Take | None:
    if not votes:
        return take
    z = np.array([o.start_s - o.offset_s for o in votes])
    w = np.array([o.peak_z - 2 for o in votes])
    support = lambda at: float(w[np.abs(z - at) <= TOL_S].sum())  # noqa: E731
    s = [support(at) for at in z]
    k = int(np.argmax(s))
    if take is None:
        return _Take(song, min(o.start_s for o in votes), now, float(z[k]), votes[k].aid)
    if s[k] > SWITCH * support(take.zero):
        take.zero, take.aid = float(z[k]), votes[k].aid
    return take


def _settle(take: _Take, votes: list[WindowObservation]) -> None:
    """One early vote can be 1 s off and still count as the same place; the later votes for it say where it is."""
    shown, aid = take.shown
    near = sorted((z, o.peak_z - 2) for o in votes if o.aid == aid and abs((z := o.start_s - o.offset_s) - shown) <= TOL_S)
    if not near:
        return
    w = np.cumsum([x[1] for x in near])
    mid = near[int(np.searchsorted(w, w[-1] / 2))][0]
    if abs(mid - shown) <= SETTLE_S:
        return
    if take.moved is None:
        take.zero = mid
    else:
        take.moved = mid


def _check(take: _Take, now: float, votes: list[WindowObservation], cqt: torch.Tensor, ref: torch.Tensor) -> None:
    a, b = round(max(take.start, now - WINDOW_S, 0) * CQT_FPS), min(cqt.shape[-1], int(now * CQT_FPS))
    q = level_rows(cqt[:, a:b])
    take.checked = now
    lo, hi = MIN_OVERLAP - len(q), len(ref) - MIN_OVERLAP
    if len(q) < MIN_OVERLAP or hi < lo:
        return
    s = position_scores(q[None], torch.tensor([len(q)]), ref, torch.arange(lo, hi + 1)[None], 0, MIN_OVERLAP)[0]
    near = F.max_pool1d(s[None], 2 * RADIUS + 1, 1, RADIUS)[0].numpy()

    def fit(zero: float) -> float:
        i = round((a / CQT_FPS - zero) * ROW_FPS) - lo
        return float(near[i]) if 0 <= i < len(near) else -1.0

    best = int(s.argmax())
    rest = s.clone()
    rest[max(0, best - APART) : best + APART + 1] = -1
    found = a / CQT_FPS - (best + lo) / ROW_FPS
    shown, _ = take.shown
    places = [take.zero, *(o.start_s - o.offset_s for o in votes)]
    if float(s[best] - rest.max()) >= LEAD and abs(found - take.found) <= TOL_S:
        places.append(found)
    take.found = found
    now_fit = fit(shown)
    if now_fit <= -1:
        return
    fits = [(fit(p), p) for p in places if abs(p - shown) > TOL_S]
    top, place = max(fits, default=(-1.0, np.nan))
    if top < now_fit + STEADY:
        take.steady = (np.nan, 0)
        return
    take.steady = (place, take.steady[1] + 1 if abs(place - take.steady[0]) <= TOL_S else 1)
    if top >= now_fit + MARGIN or take.steady[1] >= STEADY_N:
        take.moved, take.moved_aid = place, take.shown[1]


def follow_positions(live: list[dict], observations: list[WindowObservation], cqt: torch.Tensor,
                     levels: Callable[[int], torch.Tensor | None]) -> list[dict]:
    """`live` = the tracker's [{t, s}]; `observations` = every context's windows; `cqt` = (144, T) log-CQT;
    `levels(aid)` = that recording's level rows.  -> [{t, s, zero, aid}] whenever one of them changes; `s` is None
    while no song is shown.  Nothing at time t uses audio after t."""
    live = sorted(live, key=lambda x: x["t"])
    obs = sorted((o for o in observations if o.peak_z >= MIN_PEAK_Z), key=lambda o: o.end_s)
    out: list[dict] = []
    takes: dict[str, _Take] = {}
    li = head = tail = 0
    song = None
    for now in np.arange(0.0, live[-1]["t"] + TICK_S if live else 0.0, TICK_S).tolist():
        while li < len(live) and live[li]["t"] <= now:
            song = live[li]["s"]
            li += 1
        while head < len(obs) and obs[head].end_s <= now:
            head += 1
        while tail < head and obs[tail].end_s < now - WINDOW_S:
            tail += 1
        row = {"s": song, "zero": None, "aid": None}
        if song is not None:
            take = takes.get(song)
            if take is not None and now - take.last > TAKE_GAP_S:
                take = None
            since = -np.inf if take is None else take.start - TAKE_GAP_S
            votes = [o for o in obs[tail:head] if o.song_id == song and o.start_s >= since]
            take = _vote(take, song, now, votes)
            if take is not None:
                takes[song] = take
                take.last = now
                if now - take.checked >= CHECK_EVERY_S and (ref := levels(take.shown[1])) is not None:
                    _check(take, now, votes, cqt, ref)
                _settle(take, votes)
                zero, aid = take.shown
                row |= {"zero": round(zero, 1), "aid": aid}
        if not out or any(out[-1][k] != v for k, v in row.items()):
            out.append({"t": now} | row)
    return out
