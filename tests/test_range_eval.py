import json

import pytest

from live_caught import range_eval as re_

R = re_.Range
S1, S2 = "song-1", "song-2"
U, N = re_.UNKNOWN, re_.NOT_SINGING


def gt_ranges():
    return [R(0, 20, N), R(20, 60, S1), R(60, 70, N), R(70, 100, U)]


def test_self_check_confusion_is_perfect():
    g = gt_ranges()
    c = re_.confusion(g, g, 100.0)
    assert c["wrong_id"] == 0
    assert c["cells"][("song", "song")] == pytest.approx(40)
    assert c["cells"][("song", U)] == 0
    assert c["cells"][(U, U)] == pytest.approx(30)
    assert c["cells"][(N, N)] == pytest.approx(30)


def test_wrong_song_id_is_separate_from_unknown():
    g = [R(0, 50, S1), R(50, 100, N)]
    p = [R(0, 50, S2), R(50, 100, N)]
    c = re_.confusion(g, p, 100.0)
    assert c["wrong_id"] == pytest.approx(50)
    assert c["cells"][("song", "song")] == 0
    assert c["cells"][("song", U)] == 0


def test_boundary_stats_error_and_merge():
    g = [R(0, 10, N), R(10, 50, S1), R(50, 60, N)]
    p = [R(0, 10.5, N), R(10.5, 49, S1), R(49, 60, N)]
    b = re_.boundary_stats(g, p)
    assert b["start_err"] == [pytest.approx(0.5)]
    assert b["end_err"] == [pytest.approx(-1.0)]
    assert b["pieces"] == [1]


def test_fragmentation_counts_pieces_and_flips():
    g = [R(0, 100, S1)]
    p = [R(0, 40, S1), R(40, 50, U), R(50, 100, S1)]
    b = re_.boundary_stats(g, p)
    assert b["pieces"] == [2]
    assert b["flips"] == [2]


def test_synth_timeline_roundtrip_through_final_timeline():
    g = gt_ranges()
    tl = re_.synth_timeline_from_gt(g, 100.0)
    fin = re_.final_timeline(tl, 100.0, 0.0)
    c = re_.confusion(g, fin, 100.0)
    assert c["wrong_id"] == 0
    assert c["cells"][("song", "song")] > 30


def test_load_gt_rejects_test_streamer_in_dev(tmp_path):
    p = tmp_path / "x.json"
    p.write_text(json.dumps({"format": "live_sing_range/1", "video_id": "x", "split": "dev", "streamer": "두간",
                             "duration_s": 10, "ranges": []}), encoding="utf-8")
    with pytest.raises(Exception):
        re_.load_gt(p)


def test_propose_keeps_setlist_order_and_anchors():
    steps = [{"t": 2.0 * i, "p": 0.9} for i in range(400)]
    segs = [{"start_s": 100.0, "end_s": 300.0, "song_id": S1}]
    tl = {"steps": steps, "segments": segs}
    out = re_.propose_ranges(tl, [S1, S2], 800.0)
    assert [o["index"] for o in out] == [0, 1] or [o["index"] for o in out] == [1, 2]
    assert out[0]["end"] <= out[1]["start"] + 1e-6
    assert abs(out[0]["start"] - 100.0) < 8 and abs(out[0]["end"] - 300.0) < 8


def test_latency_uses_earliest_emit_time():
    """A 24 s window starting first must not hide an 8 s window that answered earlier."""
    live = [{"t": 124.0, "s": "a"}, {"t": 110.0, "s": "a"}]
    got = re_.detection_latencies([re_.Range(100.0, 200.0, "a")], live)
    assert got == {"latency": [10.0], "missed": 0}
