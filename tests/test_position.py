"""position_scores: the batched FFT must equal the direct correlation of each overlap (padding and lag sign)."""

import torch

from live_caught.position import position_scores


def test_matches_direct_correlation():
    g = torch.Generator().manual_seed(0)
    ref = torch.rand(500, 12, generator=g)
    q = torch.zeros(2, 300, 12)
    q[0] = ref[120:420] + 0.3 * torch.rand(300, 12, generator=g)
    q[1, :250] = torch.rand(250, 12, generator=g)  # shorter window
    n = torch.tensor([300, 250])
    lag = torch.tensor([[120, 0, 290, 480], [-30, 60, 240, 480]])
    got = position_scores(q, n, ref, lag, radius=0, min_overlap=200)
    z = lambda x: (x - x.mean(0)) / x.std(0, unbiased=False)
    r = z(ref)
    for w in range(2):
        x = z(q[w, : n[w]])
        for i, l in enumerate(lag[w].tolist()):
            a, b = max(0, -l), min(int(n[w]), len(ref) - l)
            u, v = x[a:b], r[a + l : b + l]
            want = (u * v).sum() / (u.square().sum() * v.square().sum()).sqrt() if b - a >= 200 else torch.tensor(-1.0)
            assert abs(got[w, i] - want) < 1e-4
    assert got[0].argmax() == 0


def test_rows_are_read_only_for_the_followed_song(tmp_path):
    """Candidates' song blobs must not carry the rows, and the pointer in the blob must lead to the right ones."""
    import numpy as np

    from live_caught.catalog import SongWork
    from live_caught.httpdb import _PackWriter, _parse_s2_song, _serialize_s2_song
    from live_caught.position import pack_rows, unpack_rows

    rng = np.random.default_rng(0)
    rows = [rng.integers(0, 4, (n, 12), dtype=np.uint8) for n in (301, 57)]
    tracks = [(i, rng.integers(0, 127, (t, 28), dtype=np.int8)) for i, t in ((4, 120), (5, 80), (9, 33))]
    w = _PackWriter(tmp_path, "s2_lv_pack", 1000)  # the second one opens a new pack
    a, b = (w.append(pack_rows(r).tobytes()) for r in rows)
    w.finalize()
    plain = _serialize_s2_song(7, SongWork(id="x"), tracks, compress=False)
    blob = _serialize_s2_song(7, SongWork(id="x"), tracks, compress=False, levels=[a, (0, 0, 0), b])
    assert len(blob) == len(plain) + 3 * 12
    got = _parse_s2_song(blob)
    assert len(got.arrangements) == 3 and got.levels == {0: a, 2: b} and a[0] != b[0]
    for (pid, off, ln), r in zip((a, b), rows):
        raw = (tmp_path / f"s2_lv_pack_{pid:04d}.bin").read_bytes()[off : off + ln]
        assert (unpack_rows(np.frombuffer(raw, np.uint8).reshape(-1, 3)) == r).all()
