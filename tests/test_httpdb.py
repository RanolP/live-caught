"""Tests for constant-RAM Acoustic B+Tree & HTTP Range transport (`live_caught.httpdb`)."""

from __future__ import annotations

from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
import tempfile
import threading
import unittest

import numpy as np

from live_caught.catalog import SongCatalog
from live_caught.httpdb import HttpDBConfig, HttpVectorDB, build_http_db
from live_caught.signals import MultiSignalTrack
from live_caught.vectordb import ExternalVectorDB


def _make_synthetic_db(
    n_songs: int = 40,
    shingles_per_song: int = 24,
    embed_dim: int = 128,
    seed: int = 42,
) -> tuple[ExternalVectorDB, SongCatalog, dict[int, tuple[np.ndarray, np.ndarray, MultiSignalTrack]]]:
    rng = np.random.default_rng(seed)
    db = ExternalVectorDB(embed_dim=embed_dim)
    cat = SongCatalog()
    truth: dict[int, tuple[np.ndarray, np.ndarray, MultiSignalTrack]] = {}

    for i in range(n_songs):
        work = cat.register_or_merge(
            title={"original": f"Test Song {i:03d}", "en": [f"TS{i}"]},
            artist=f"Artist {i % 7}",
        )
        # Cluster each song's shingles around a distinct base direction + smooth drift
        base = rng.standard_normal(embed_dim).astype(np.float32)
        base /= np.linalg.norm(base) + 1e-6
        noise = rng.standard_normal((shingles_per_song, embed_dim)).astype(np.float32) * 0.25
        embs = base[None, :] + noise
        embs /= np.linalg.norm(embs, axis=1, keepdims=True) + 1e-6
        offs = np.arange(shingles_per_song, dtype=np.float32) * 2.0

        # Deterministic Stage-2 track (250 frames @ 5fps = 50s)
        t5 = 250
        bass = np.abs(rng.standard_normal((t5, 12)).astype(np.float32))
        bass /= np.linalg.norm(bass, axis=1, keepdims=True) + 1e-6
        dlnco = np.abs(rng.standard_normal((t5, 12)).astype(np.float32))
        dlnco /= np.linalg.norm(dlnco, axis=1, keepdims=True) + 1e-6
        onset = rng.standard_normal((t5, 4)).astype(np.float32)
        onset = (onset - onset.mean(axis=0, keepdims=True)) / (onset.std(axis=0, keepdims=True) + 1e-5)
        s2 = MultiSignalTrack(
            bass_chroma=bass,
            cens_chroma=np.empty((t5, 12), dtype=np.float32),
            dlnco=dlnco,
            onset_flux=onset,
            fps=5.0,
        )
        db.add_song(work.id, embs, offs, stage2_track=s2)
        truth[i] = (embs, offs, s2)
    return db, cat, truth


class _RangeStaticServer:
    """Minimal HTTP/1.1 server supporting `Range: bytes=a-b` -> `206 Partial Content` + CORS."""

    def __init__(self, root: Path) -> None:
        self.root = root
        self.requests_seen: list[tuple[str, str | None, int]] = []
        root_ref = self.root
        log_ref = self.requests_seen

        class Handler(BaseHTTPRequestHandler):
            protocol_version = "HTTP/1.1"

            def log_message(self, format, *args):
                return

            def do_GET(self):
                rel = self.path.split("?", 1)[0].lstrip("/")
                fpath = (root_ref / rel).resolve()
                if not fpath.is_file() or not str(fpath).startswith(str(root_ref.resolve())):
                    self.send_response(404)
                    self.send_header("Content-Length", "0")
                    self.end_headers()
                    log_ref.append((rel, self.headers.get("Range"), 404))
                    return

                total = fpath.stat().st_size
                rng_hdr = self.headers.get("Range")
                if rng_hdr and rng_hdr.startswith("bytes="):
                    lo_s, hi_s = rng_hdr[6:].split("-", 1)
                    lo = int(lo_s) if lo_s else 0
                    hi = int(hi_s) if hi_s else total - 1
                    hi = min(hi, total - 1)
                    with open(fpath, "rb") as f:
                        f.seek(lo)
                        chunk = f.read(hi - lo + 1)
                    self.send_response(206)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Range", f"bytes {lo}-{hi}/{total}")
                    self.send_header("Content-Length", str(len(chunk)))
                    self.end_headers()
                    self.wfile.write(chunk)
                    log_ref.append((rel, rng_hdr, 206))
                else:
                    data = fpath.read_bytes()
                    self.send_response(200)
                    self.send_header("Accept-Ranges", "bytes")
                    self.send_header("Access-Control-Allow-Origin", "*")
                    self.send_header("Content-Length", str(len(data)))
                    self.end_headers()
                    self.wfile.write(data)
                    log_ref.append((rel, None, 200))

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.port = self.httpd.server_address[1]
        self.url = f"http://127.0.0.1:{self.port}/"
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self) -> _RangeStaticServer:
        self.thread.start()
        return self

    def __exit__(self, *args) -> None:
        self.httpd.shutdown()
        self.httpd.server_close()


class TestHttpVectorDB(unittest.TestCase):
    def test_multilevel_btree_and_http_range_roundtrip(self) -> None:
        db, cat, truth = _make_synthetic_db(n_songs=36, shingles_per_song=20, seed=7)
        with tempfile.TemporaryDirectory() as tmp:
            root = Path(tmp)
            db_dir = root / "db"
            # Force depth >= 3 by using small leaf cap and small branch_factor=4
            cfg = HttpDBConfig(
                leaf_max_bytes=16 + 40 * 32,  # max 32 shingles/leaf -> ~25+ leaves
                branch_factor=4,  # 4^2 = 16 < 25 -> forces depth 3!
                pack_max_bytes=8192,  # forces multiple Stage-1 & Stage-2 pack files
                pq_m=32,
                pq_k=64,
                pq_train_samples=512,
                pq_iters=6,
                kmeans_iters=6,
                cohort_size=128,
                csls_k=10,
                boundary_ratio=0.92,
                seed=7,
            )
            manifest = build_http_db(db, cat, db_dir, config=cfg, version_tag="test-v1")
            st = manifest["stats"]
            self.assertGreaterEqual(st["tree_depth"], 3)
            self.assertLessEqual(st["max_observed_leaf_bytes"], cfg.leaf_max_bytes)
            self.assertGreater(len(manifest["files"]["s1_leaf_packs"]), 1)
            self.assertGreater(len(manifest["files"]["s2_packs"]), 1)

            with _RangeStaticServer(root) as srv:
                with HttpVectorDB(
                    srv.url + "db/",
                    route_cache_pages=4,
                    leaf_cache_pages=2,
                    s2_dir_cache_pages=2,
                    s2_song_cache_items=4,
                    keep_reads=False,
                ) as client:
                    # Query song #17 with noisy 6-hop live embeddings + +2 semitone shifted Stage-2 query!
                    target = 17
                    embs_t, offs_t, s2_t = truth[target]
                    rng = np.random.default_rng(99)
                    q_embs = embs_t[4:10] + rng.standard_normal((6, 128)).astype(np.float32) * 0.15
                    q_embs /= np.linalg.norm(q_embs, axis=1, keepdims=True)
                    q_offs = np.arange(6, dtype=np.float32) * 2.0  # true delta = +8.0s

                    # Slice 16s (80 frames @ 5fps) starting at 8.0s (frame 40), shifted by +2 semitones
                    shift = 2
                    q_sig = MultiSignalTrack(
                        bass_chroma=np.roll(s2_t.bass_chroma[40:120], shift, axis=1),
                        cens_chroma=np.empty((80, 12), dtype=np.float32),
                        dlnco=np.roll(s2_t.dlnco[40:120], shift, axis=1),
                        onset_flux=s2_t.onset_flux[40:120],
                        fps=5.0,
                    )

                    hits = client.detect_window(q_embs, q_offs, q_sig, nprobe=3, top_k=6)
                    self.assertTrue(hits)
                    self.assertEqual(hits[0].song_idx, target)
                    self.assertEqual(hits[0].work.display_title, f"Test Song {target:03d}")
                    self.assertAlmostEqual(hits[0].offset_s, 8.0, delta=0.4)
                    self.assertEqual(hits[0].semitone, shift)
                    self.assertGreater(hits[0].peak_zscore, 4.0)

                    # Verify real HTTP 206 Partial Content Range requests were used
                    statuses_206 = [code for _, hdr, code in srv.requests_seen if hdr is not None and code == 206]
                    self.assertGreater(len(statuses_206), 0)

                    # Exercise LRU cap across 15 distinct songs and verify resident bytes remain bounded
                    for sid in range(15):
                        b = client.fetch_song(sid)
                        self.assertEqual(b.song_idx, sid)
                    self.assertLessEqual(len(client._s2_cache), 4)
                    self.assertLessEqual(len(client._leaf_cache), 2)
                    self.assertLessEqual(len(client._route_cache), 4)
                    mem = client.memory_bytes()
                    self.assertLess(mem["total_resident_bytes"], 512 * 1024)

    def test_multi_origin_stage2_spillover(self) -> None:
        """Verify packs 0..0 can serve from Origin A (e.g. GitHub Pages) and pack 1+ from Origin B (e.g. R2)."""
        db, cat, _ = _make_synthetic_db(n_songs=12, shingles_per_song=12, seed=11)
        with tempfile.TemporaryDirectory() as tmp_a, tempfile.TemporaryDirectory() as tmp_b:
            dir_a = Path(tmp_a)
            dir_b = Path(tmp_b)
            with _RangeStaticServer(dir_a) as srv_a, _RangeStaticServer(dir_b) as srv_b:
                cfg = HttpDBConfig(
                    leaf_max_bytes=16 + 40 * 48,
                    branch_factor=16,
                    pack_max_bytes=32_000,  # forces multiple s2_pack files (~7 KB/song -> ~4 songs/pack)
                    pq_m=32,
                    pq_k=32,
                    pq_train_samples=128,
                    pq_iters=4,
                    kmeans_iters=4,
                    cohort_size=64,
                    csls_k=8,
                    boundary_ratio=None,
                    stage2_origins=(
                        {"max_pack": 0, "base_url": "./"},
                        {"max_pack": 999_999, "base_url": srv_b.url},
                    ),
                )
                manifest = build_http_db(db, cat, dir_a / "db", config=cfg)
                s2_packs = manifest["files"]["s2_packs"]
                self.assertGreater(len(s2_packs), 1)
                # Move pack >= 1 exclusively to Origin B (delete from Origin A!)
                for p in s2_packs:
                    if p["pack_id"] >= 1:
                        src = dir_a / "db" / p["path"]
                        (dir_b / p["path"]).write_bytes(src.read_bytes())
                        src.unlink()

                with HttpVectorDB(srv_a.url + "db/") as client:
                    b0 = client.fetch_song(0)
                    b_last = client.fetch_song(11)
                    self.assertEqual(b0.work.display_title, "Test Song 000")
                    self.assertEqual(b_last.work.display_title, "Test Song 011")

                # Confirm Origin A served s2_pack_0000 and Origin B served the overflow pack
                self.assertTrue(any("s2_pack_0000.bin" in p for p, _, c in srv_a.requests_seen if c == 206))
                self.assertTrue(any("s2_pack_000" in p and p != "s2_pack_0000.bin" for p, _, c in srv_b.requests_seen if c == 206))

    def test_compressed_vs_uncompressed_modes(self) -> None:
        """Verify compressed (PQ16 + 4-bit sqrt + deflate-raw) shrinks DB while preserving detection."""
        db, cat, truth = _make_synthetic_db(n_songs=20, shingles_per_song=24, seed=19)
        with tempfile.TemporaryDirectory() as tmp_raw, tempfile.TemporaryDirectory() as tmp_comp:
            raw_m = build_http_db(
                db,
                cat,
                tmp_raw,
                config=HttpDBConfig(
                    pq_m=32,
                    pq_k=64,
                    pq_train_samples=256,
                    pq_iters=5,
                    kmeans_iters=5,
                    cohort_size=64,
                    compress_leaves=False,
                    stage2_4bit=False,
                    compress_stage2=False,
                ),
            )
            comp_m = build_http_db(
                db,
                cat,
                tmp_comp,
                config=HttpDBConfig(
                    pq_m=16,
                    pq_k=64,
                    pq_train_samples=256,
                    pq_iters=5,
                    kmeans_iters=5,
                    cohort_size=64,
                    compress_leaves=True,
                    stage2_4bit=True,
                    compress_stage2=True,
                ),
            )
            self.assertLess(comp_m["stats"]["stage1_total_bytes"], raw_m["stats"]["stage1_total_bytes"])
            self.assertLess(comp_m["stats"]["stage2_total_bytes"], raw_m["stats"]["stage2_total_bytes"] * 0.65)

            target = 9
            embs_t, _, s2_t = truth[target]
            q_embs = embs_t[2:8]
            q_offs = np.arange(6, dtype=np.float32) * 2.0
            q_sig = MultiSignalTrack(
                bass_chroma=np.roll(s2_t.bass_chroma[20:100], -3, axis=1),
                cens_chroma=np.empty((80, 12), dtype=np.float32),
                dlnco=np.roll(s2_t.dlnco[20:100], -3, axis=1),
                onset_flux=s2_t.onset_flux[20:100],
                fps=5.0,
            )
            for path in (tmp_raw, tmp_comp):
                with HttpVectorDB(path) as client:
                    hits = client.detect_window(q_embs, q_offs, q_sig, nprobe=2, top_k=5)
                    self.assertEqual(hits[0].song_idx, target)
                    self.assertEqual(hits[0].semitone, -3)
                    self.assertAlmostEqual(hits[0].offset_s, 4.0, delta=0.4)

    def test_stage1_score_map_reaches_http_client(self) -> None:
        """A calibrated DB exported without its score map would report scores below the tracker's thresholds."""
        db, cat, truth = _make_synthetic_db(n_songs=12, seed=5)
        cfg = HttpDBConfig(pq_k=64, pq_train_samples=256, pq_iters=5, kmeans_iters=5, cohort_size=64)
        q, offs = truth[3][0][2:8], np.arange(6, dtype=np.float32) * 2.0
        hits = []
        for scale, offset in ((1.0, 0.0), (0.895, 0.1575)):
            db.s1_scale, db.s1_offset = scale, offset
            with tempfile.TemporaryDirectory() as tmp:
                build_http_db(db, cat, tmp, config=cfg)
                with HttpVectorDB(tmp) as client:
                    hits.append(client.search_stage1(q, offs, nprobe=2, top_k=5))
        plain, mapped = hits
        self.assertEqual([c.song_idx for c in plain], [c.song_idx for c in mapped])
        for a, b in zip(plain, mapped):
            self.assertAlmostEqual(b.raw_score, 0.895 * a.raw_score + 0.1575, places=5)


if __name__ == "__main__":
    unittest.main()
