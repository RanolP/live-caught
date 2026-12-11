"""Regression: a lock must follow playback.  Before the check, a hub song that kept matching one fixed passage (offset
standing still, key wandering) stayed locked for up to 968 s on the dev VODs."""
from types import SimpleNamespace

import numpy as np

from live_caught import tracking
from live_caught.tracking import Stage3StreamTracker, StreamTrackerConfig


def _run(monkeypatch, offset_at, key_at, n=40):
    """Tracked flags per 2 s step when the aligner reports a lock-worthy first window, then weak (z=2.8) ones."""
    step = {"i": 0}

    def align(q, r, coarse_offset_s=None, search_radius_s=8.0):
        i = step["i"]
        return SimpleNamespace(peak_zscore=4.0 if i == 0 else 2.8, combined_score=1.0,
                               best_offset_s=offset_at(i), best_semitone=key_at(i))

    monkeypatch.setattr(tracking, "align_multisignal_fft", align)
    db = SimpleNamespace(get_stage2_track=lambda a: SimpleNamespace(bass_chroma=np.zeros((25 * 300, 12)), fps=25.0))
    cat = SimpleNamespace(get=lambda s: None, title_of=lambda s: s, artist_of=lambda s: None)
    # only the stay rule is under test: no second lock
    cfg = StreamTrackerConfig(confirm_lock_peak_z=99.0)
    tr = Stage3StreamTracker(db, {"a": [0]}, cat, cfg)
    out = []
    for i in range(n):
        step["i"] = i
        out.append(tr.step(2.0 * i, 2.0 * i + 8, None, [("a", 0, 0.0, 0.9)]).tracked)
    return out


def test_playback_stays_locked(monkeypatch):
    assert all(_run(monkeypatch, lambda i: 50 + 2.0 * i, lambda i: 0))


def test_standing_still_loses_lock(monkeypatch):
    assert sum(_run(monkeypatch, lambda i: 50.0, lambda i: 0)) == 1


def test_wandering_key_loses_lock(monkeypatch):
    assert sum(_run(monkeypatch, lambda i: 50 + 2.0 * i, lambda i: i % 12)) <= 4
