"""follow_positions on hand-made observations: a slightly wrong first vote, and a passage sung again."""

from types import SimpleNamespace

import pytest
import torch

from live_caught.song_position import follow_positions


def run(windows, end):
    obs = [SimpleNamespace(song_id="a", aid=1, start_s=t, end_s=t + 8.0, offset_s=t - zero, peak_z=z) for t, zero, z in windows]
    return follow_positions([{"t": 8.0, "s": "a"}, {"t": end, "s": None}], obs, torch.zeros(144, 25), lambda aid: None)


def test_later_votes_correct_a_first_vote_that_is_1_s_off():
    out = run([(0.0, 1.1, 3.0), *((t, 0.0, 3.0) for t in (2.0, 4.0, 6.0, 8.0))], 30.0)
    assert out[0] | {"t": None} == {"t": None, "s": None, "zero": None, "aid": None}
    zeros = [x["zero"] for x in out if x["s"] == "a"]
    assert zeros == [pytest.approx(1.1), pytest.approx(0.0)]


def test_a_repeated_passage_moves_the_place():
    out = run([(2.0 * i, 0.0 if i < 20 else 30.0, 3.0) for i in range(45)], 98.0)
    assert [x["zero"] for x in out if x["s"] == "a"] == [0.0, 30.0]


def test_nothing_uses_later_audio():
    windows = [(2.0 * i, 0.0 if i < 20 else 30.0, 3.0) for i in range(45)]
    assert [x for x in run(windows[:30], 98.0) if x["t"] < 66] == [x for x in run(windows, 98.0) if x["t"] < 66]


def test_position_share_counts_unplaced_and_unmatched_time_as_wrong(monkeypatch):
    from pathlib import Path

    monkeypatch.syspath_prepend(str(Path(__file__).resolve().parents[1] / "scripts"))
    from live_caught.range_eval import Range
    from score_site_eval import position_share

    hand = [Range(0.0, 100.0, "a")]
    takes = [{"start": 0.0, "end": 100.0, "zeros": {"x": 5.0, "y": None}}]
    shown = [(0.0, None, None), (10.0, 5.9, "x"), (60.0, 6.1, "x"), (70.0, 5.0, "y")]
    positions = [{"t": t, "s": "a", "zero": z, "src": s} for t, z, s in shown]
    assert position_share(takes, positions, hand) == pytest.approx(0.5)
