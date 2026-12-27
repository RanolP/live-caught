"""Regressions for the v0.7.0 alignment pillars: zero-mean Stage 2, change-point, Unknown Song walk."""
import numpy as np
import pytest

from live_caught import signals
from live_caught import range_eval as R
from live_caught.refine import best_change_interval, fit_song, refine_timeline, refine_unknown, snap_starts
from live_caught.signals import MultiSignalTrack, stage2_view, zero_mean_rows


def _track(rng, T=50):
    return MultiSignalTrack(rng.random((T, 12), dtype=np.float32), rng.random((T, 12), dtype=np.float32),
                            rng.random((T, 12), dtype=np.float32), rng.random(T, dtype=np.float32), 25.0)


def test_stage2_view_is_identity_when_flag_off(monkeypatch):
    monkeypatch.setattr(signals, "STAGE2_ZERO_MEAN", False)
    t = _track(np.random.default_rng(0))
    assert stage2_view(t) is t


def test_zero_mean_ignores_constant_chroma_offset(monkeypatch):
    # The raw-chroma failure: a flat per-frame offset (BGM floor) inflates every key's correlation.
    rng = np.random.default_rng(1)
    x = rng.random((40, 12)).astype(np.float32)
    np.testing.assert_allclose(zero_mean_rows(x), zero_mean_rows(x + 3.0), atol=1e-5)
    monkeypatch.setattr(signals, "STAGE2_ZERO_MEAN", True)
    v = stage2_view(_track(rng))
    np.testing.assert_allclose(v.bass_chroma.mean(axis=1), 0.0, atol=1e-5)
    np.testing.assert_allclose(np.linalg.norm(v.dlnco, axis=1), 1.0, atol=1e-3)


def test_best_change_interval_finds_matching_run():
    sim = np.full(200, -0.2, dtype=np.float32)
    sim[60:150] = 0.5
    sim[100] = -0.3  # one bad frame inside the song must not split it
    b, e, s = best_change_interval(sim, 0.10)
    assert (b, e) == (60, 150) and s > 0


def test_refine_unknown_trims_silence_and_bridges_short_gap():
    fps, T = 25, 25 * 120
    act = np.zeros(T, dtype=np.float32)
    act[25 * 30:25 * 80] = 1.0
    act[25 * 50:25 * 50 + 8] = 0.0  # 0.32 s dropout inside the song
    sig = (act, act, act, act)
    s, e = refine_unknown(sig, 20.0, 60.0, prev_end_s=0.0, next_start_s=110.0, fps=fps)
    assert s == pytest.approx(30.0, abs=0.1)  # leading silence trimmed
    assert e == pytest.approx(80.0, abs=0.1)  # walked past the dropout to the true end


FPS = 5.0


def _rand_track(rng, T):
    return MultiSignalTrack(rng.random((T, 12), dtype=np.float32), np.zeros((T, 12), np.float32),
                            rng.random((T, 12), dtype=np.float32), rng.standard_normal((T, 4)).astype(np.float32), FPS)


def _paste(q, r, off, key):
    """Write reference r into VOD q from frame off (may be negative), chroma rolled up by key semitones."""
    s0 = max(0, off)
    for name in ("bass_chroma", "dlnco", "onset_flux"):
        src = getattr(r, name)
        if name != "onset_flux":
            src = np.roll(src, key, axis=1)
        getattr(q, name)[s0:off + len(src)] = src[s0 - off:]


@pytest.mark.parametrize("off, want", [(300, (60.0, 180.0)), (-40, (0.0, 112.0))])
def test_fit_song_recovers_key_and_offset(off, want):
    rng = np.random.default_rng(0)
    r, q = _rand_track(rng, 600), _rand_track(rng, 2000)
    _paste(q, r, off, 3)
    fit = fit_song(q, {1: r}, max(0, off) / FPS + 20, (off + 600) / FPS - 20, 0.0, 1e9)
    assert (fit.start_s, fit.end_s) == want


class _DB:
    def __init__(self, r):
        self.r = r

    def get_stage2_track(self, aid):
        return self.r


def test_refine_grows_song_over_its_own_unknown_edges():
    # True song 84-204 s; the tracker locked late (100-180), so the coarse timeline has >=10 s Unknown Song on both
    # sides.  Those Unknown pieces must not bound the full-song fit.
    rng = np.random.default_rng(1)
    dur = 300.0
    r, q = _rand_track(rng, 600), _rand_track(rng, int(dur * FPS))
    _paste(q, r, 420, 0)
    steps = [{"t": float(t), "p": 1.0 if 84 <= t + R.STEP_SHIFT_S < 204 else 0.0} for t in range(-3, 297, 2)]
    tl = {"segments": [{"start_s": 100.0, "end_s": 180.0, "song_id": "a"}], "steps": steps}
    assert [x.label for x in R.final_timeline(tl, dur)].count(R.UNKNOWN) == 2
    cqt = np.zeros((84, int(dur * 25)), np.float32)
    _, segs = refine_timeline(tl, dur, q, cqt, _DB(r), {"a": [1]})
    assert (segs[0]["start_s"], segs[0]["end_s"]) == (84.0, 204.0)


def test_snapped_start_takes_unknown_lead_in_but_not_the_song_before(monkeypatch):
    # A net that hears the start at 95 s, inside the Unknown piece before the DB song, and louder at 40 s, inside song a.
    from live_caught import start_net

    def probs(net, cqt, anchor):
        first, p = anchor + start_net.AFTER - start_net.T, np.zeros(start_net.T + 1, np.float32)
        for t, v in ((95, 0.3), (40, 0.6)):
            if 0 <= t * 25 - first < start_net.T:
                p[t * 25 - first] = v
        return first, p

    monkeypatch.setattr(start_net, "start_probs", probs)
    rs = [R.Range(10.0, 80.0, "a"), R.Range(90.0, 100.0, R.UNKNOWN), R.Range(100.0, 200.0, "b")]
    out = snap_starts(rs, {}, np.zeros((144, 5000), np.float32), [None])
    assert [(x.label, x.end) for x in out] == [("a", 80.0), ("b", 200.0)]
    assert abs(out[1].start - 95.0) < 0.5
