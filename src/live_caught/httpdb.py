"""Acoustic B+Tree vector DB over static HTTP Range requests.

Partitions `ExternalVectorDB` into:
  1. `s1_meta.bin` (~400 KB, pinned O(1) RAM): shared Residual PQ32x256 codebook,
     fixed CSLS cohort, and the L0 root routing node.
  2. `s1_l{level}_pack_XXXX.bin` (optional, only when tree depth >= 2): fixed-cap
     internal spherical routing nodes (<= 384 children, <= 54 KB each).
  3. `s1_leaf_pack_XXXX.bin` (<= 16 MiB packs): 64 KB-capped Acoustic B+Tree leaves
     storing 40-byte SoA PQ32 shingles with quantized CSLS hubness and optional
     Voronoi boundary replication.
  4. `s2_dir.bin` (12 B/song, Range-paged in 6 KB chunks) + `s2_pack_XXXX.bin`:
     cold per-song Stage-2 multi-signal tracks with embedded JSON `SongWork` metadata,
     fetched on demand only for Top-K Stage-1 candidates.
     `s2_lv_pack_XXXX.bin` (optional): band-level rows, read only for the arrangement being followed.
  5. `manifest.json`: format metadata, SHA-256 digests, and pack-range `origins`
     so a site can start on GitHub Pages (< 1 GB) and spill overflow packs to R2/S3
     with zero client changes.
"""

from __future__ import annotations

from collections import OrderedDict
from dataclasses import dataclass, field
import hashlib
import http.client
import json
from pathlib import Path
import struct
import time
from typing import Protocol
from urllib.parse import urljoin, urlparse
import urllib.request
import zlib

import numpy as np

from .catalog import SongCatalog, SongWork
from .signals import MultiSignalTrack, align_multisignal_fft
from .vectordb import ExternalVectorDB, dequantize_unit_int8, quantize_unit_int8, unpack_multisignal_int8

FORMAT_VERSION = "lcvt1"
MAGIC_META = b"LCMT"
MAGIC_ROUTE = b"LCRT"
MAGIC_LEAF = b"LCLF"
MAGIC_S2 = b"LCS2"

META_HEADER_FMT = "<4sIHHHHHHffI"
META_HEADER_SIZE = struct.calcsize(META_HEADER_FMT)  # 32 bytes
ROUTE_HEADER_FMT = "<4sHHII"
ROUTE_HEADER_SIZE = struct.calcsize(ROUTE_HEADER_FMT)  # 16 bytes
LEAF_HEADER_FMT = "<4sIII"
LEAF_HEADER_SIZE = struct.calcsize(LEAF_HEADER_FMT)  # 16 bytes
LEAF_FLAG_DEFLATE_RAW = 1

S2_HEADER_FMT = "<4sIIHBB"  # magic, song_idx, meta_len, n_arrs, fps_x10, flags
S2_HEADER_SIZE = struct.calcsize(S2_HEADER_FMT)  # 16 bytes
S2_FLAG_4BIT_SQRT = 1
S2_FLAG_DEFLATE_RAW = 2
S2_FLAG_LEVELS = 4  # after the tracks, per arrangement: u32 pack id, offset and length of its band-level rows (length 0: none)

S2_DIR_RECORD_SIZE = 12  # <III: pack_id, offset, length
S2_DIR_PAGE_SONGS = 512  # 6,144 bytes per paged Range fetch

# Default GitHub Pages published-site limit (1 GB) with headroom for index.html & manifest
GH_PAGES_LIMIT_BYTES = 1024 * 1024 * 1024
GH_PAGES_WARN_BYTES = 950 * 1024 * 1024


@dataclass(frozen=True)
class HttpDBConfig:
    """Build parameters controlling page sizes, tree fanout, PQ compression, and HTTP packs."""

    leaf_max_bytes: int = 65_536  # Hard 64 KB uncompressed cap per leaf page
    branch_factor: int = 384  # Max children per routing node (~54 KB)
    pack_max_bytes: int = 16 * 1024 * 1024  # 16 MiB max pack file (GH Pages / CF Pages safe)
    pq_m: int = 32  # bytes per compressed Stage-1 vector; 16 makes a smaller DB with lower recall (benchmarks/db-access)
    pq_k: int = 256  # 8-bit codebook per subspace
    pq_train_samples: int = 32_768
    pq_iters: int = 12
    kmeans_iters: int = 10
    cohort_size: int = 2_000
    csls_k: int = 20
    boundary_ratio: float | None = 0.94  # Replicate near-border shingles to 2nd leaf; None disables
    compress_leaves: bool = True  # Sort leaf SoA + deflate-raw per leaf (~1.3-1.4x smaller)
    stage2_4bit: bool = True  # sqrt-companded 4-bit Stage-2 packing (2x smaller, 100/100 offset match)
    compress_stage2: bool = True  # deflate-raw per LCS2 song blob (with 4-bit: ~3.7x smaller, <0.1ms decomp)
    deflate_level: int = 6
    seed: int = 0
    stage1_leaf_origins: tuple[dict, ...] = field(default_factory=lambda: ({"max_pack": 999_999, "base_url": "./"},))
    stage1_route_origins: tuple[dict, ...] = field(default_factory=lambda: ({"max_pack": 999_999, "base_url": "./"},))
    stage2_origins: tuple[dict, ...] = field(default_factory=lambda: ({"max_pack": 999_999, "base_url": "./"},))

    @property
    def bytes_per_shingle(self) -> int:
        # song_id(4) + offset_ds(2) + pq_codes(pq_m) + arr_local(1) + ref_hub_q(1)
        return 8 + self.pq_m

    @property
    def max_leaf_items(self) -> int:
        return max(16, (self.leaf_max_bytes - LEAF_HEADER_SIZE) // self.bytes_per_shingle)


@dataclass(frozen=True)
class Stage1Candidate:
    """Candidate returned by Stage-1 Multi-Hop Single-Probe voting."""

    song_idx: int
    arr_local: int
    coarse_offset_s: float
    raw_score: float
    csls_score: float
    inliers: int


@dataclass(frozen=True)
class SongBundle:
    """Hydrated per-song Stage-2 arrangements and canonical SongWork metadata."""

    song_idx: int
    work: SongWork
    arrangements: dict[int, MultiSignalTrack]  # keyed by arr_local (0..n_arrs-1)
    arr_ids: dict[int, int]  # arr_local -> original arrangement_id
    levels: dict[int, tuple[int, int, int]] = field(default_factory=dict)  # arr_local -> (pack, offset, length) of its rows


@dataclass(frozen=True)
class HttpDetectionCandidate:
    """Combined Stage-1 + Stage-2 FFT verified candidate."""

    song_idx: int
    work: SongWork
    arr_local: int
    arr_id: int
    score: float
    peak_zscore: float
    stage1_score: float
    offset_s: float
    semitone: int


@dataclass
class TransportStats:
    requests: int = 0
    bytes_read: int = 0
    range_requests: int = 0
    cache_hits: int = 0
    cache_misses: int = 0


class RangeTransport(Protocol):
    """Minimal byte-range transport abstraction implemented by local disk and HTTP."""

    stats: TransportStats

    def read_full(self, rel_path: str, base_url: str | None = None) -> bytes: ...

    def read_range(self, rel_path: str, start: int, length: int, base_url: str | None = None) -> bytes: ...

    def close(self) -> None: ...


class LocalRangeTransport:
    """Zero-network disk Range reader for offline verification and local hosting."""

    def __init__(self, root_dir: str | Path) -> None:
        self.root_dir = Path(root_dir)
        self.stats = TransportStats()

    def _resolve(self, rel_path: str, base_url: str | None = None) -> Path:
        if base_url and base_url not in ("./", "."):
            p = Path(base_url)
            if p.is_absolute():
                return p / rel_path
            return self.root_dir / p / rel_path
        return self.root_dir / rel_path

    def read_full(self, rel_path: str, base_url: str | None = None) -> bytes:
        data = self._resolve(rel_path, base_url).read_bytes()
        self.stats.requests += 1
        self.stats.bytes_read += len(data)
        return data

    def read_range(self, rel_path: str, start: int, length: int, base_url: str | None = None) -> bytes:
        path = self._resolve(rel_path, base_url)
        with open(path, "rb") as f:
            f.seek(start)
            data = f.read(length)
        self.stats.requests += 1
        self.stats.range_requests += 1
        self.stats.bytes_read += len(data)
        return data

    def close(self) -> None:
        return None


class HttpRangeTransport:
    """Persistent-connection HTTP/HTTPS Range reader compatible with GitHub Pages, R2, and S3."""

    def __init__(self, base_url: str, timeout: float = 15.0) -> None:
        self.base_url = base_url if base_url.endswith("/") else base_url + "/"
        self.timeout = timeout
        self.stats = TransportStats()
        self._conns: dict[tuple[str, str, int | None], http.client.HTTPConnection] = {}

    def _full_url(self, rel_path: str, base_url: str | None = None) -> str:
        origin = self.base_url
        if base_url and base_url not in ("./", "."):
            if base_url.startswith(("http://", "https://")):
                origin = base_url if base_url.endswith("/") else base_url + "/"
            else:
                origin = urljoin(self.base_url, base_url if base_url.endswith("/") else base_url + "/")
        return urljoin(origin, rel_path.lstrip("/"))

    def _get_conn(self, scheme: str, host: str, port: int | None) -> http.client.HTTPConnection:
        key = (scheme, host, port)
        conn = self._conns.get(key)
        if conn is None:
            if scheme == "https":
                conn = http.client.HTTPSConnection(host, port=port, timeout=self.timeout)
            else:
                conn = http.client.HTTPConnection(host, port=port, timeout=self.timeout)
            self._conns[key] = conn
        return conn

    def _request(self, url: str, headers: dict[str, str] | None = None, max_redirects: int = 5) -> tuple[int, bytes]:
        req_headers = {"Accept-Encoding": "identity", "User-Agent": "live-caught-httpdb/1"}
        if headers:
            req_headers.update(headers)

        cur_url = url
        for _ in range(max_redirects + 1):
            parsed = urlparse(cur_url)
            target = parsed.path or "/"
            if parsed.query:
                target += "?" + parsed.query
            key = (parsed.scheme, parsed.hostname or "", parsed.port)
            for attempt in range(2):
                conn = self._get_conn(*key)
                try:
                    conn.request("GET", target, headers=req_headers)
                    resp = conn.getresponse()
                    status = resp.status
                    body = resp.read()
                    if status in (301, 302, 303, 307, 308):
                        loc = resp.getheader("Location")
                        if not loc:
                            raise RuntimeError(f"Redirect without Location from {cur_url}")
                        cur_url = urljoin(cur_url, loc)
                        break
                    return status, body
                except (http.client.HTTPException, OSError):
                    conn.close()
                    self._conns.pop(key, None)
                    if attempt == 1:
                        # Final fallback through urllib
                        req = urllib.request.Request(cur_url, headers=req_headers)
                        with urllib.request.urlopen(req, timeout=self.timeout) as r:
                            return int(r.status), r.read()
            else:
                continue
            continue
        raise RuntimeError(f"Too many redirects fetching {url}")

    def read_full(self, rel_path: str, base_url: str | None = None) -> bytes:
        url = self._full_url(rel_path, base_url)
        status, body = self._request(url)
        if status not in (200, 206):
            raise RuntimeError(f"HTTP {status} fetching {url}")
        self.stats.requests += 1
        self.stats.bytes_read += len(body)
        return body

    def read_range(self, rel_path: str, start: int, length: int, base_url: str | None = None) -> bytes:
        if length <= 0:
            return b""
        url = self._full_url(rel_path, base_url)
        end = start + length - 1
        status, body = self._request(url, headers={"Range": f"bytes={start}-{end}"})
        if status == 206:
            data = body
        elif status == 200:
            # Server ignored Range header; slice requested span safely
            data = body[start : start + length]
        else:
            raise RuntimeError(f"HTTP {status} fetching Range bytes={start}-{end} from {url}")
        self.stats.requests += 1
        self.stats.range_requests += 1
        self.stats.bytes_read += len(body)
        return data

    def close(self) -> None:
        for conn in self._conns.values():
            try:
                conn.close()
            except Exception:
                pass
        self._conns.clear()


# ---------------------------------------------------------------------------
# Pure-NumPy Spherical Clustering, Recursive B+Tree Splitting, and Residual PQ
# ---------------------------------------------------------------------------


def _normalize_rows(x: np.ndarray) -> np.ndarray:
    norms = np.linalg.norm(x, axis=1, keepdims=True)
    return (x / np.maximum(norms, 1e-8)).astype(np.float32, copy=False)


def _spherical_kmeans(
    x: np.ndarray,
    k: int,
    iters: int,
    rng: np.random.Generator,
    chunk_size: int = 8192,
) -> tuple[np.ndarray, np.ndarray]:
    """Fast chunked spherical k-means returning (unit_centroids [k, D], labels [N])."""
    n, d = x.shape
    k = max(1, min(k, n))
    if k == 1:
        c = _normalize_rows(x.mean(axis=0, keepdims=True))
        return c, np.zeros(n, dtype=np.int32)

    # Seed centroids deterministically without replacement
    init_idx = rng.choice(n, size=k, replace=False)
    centroids = _normalize_rows(x[init_idx].copy())
    labels = np.empty(n, dtype=np.int32)

    for _ in range(max(1, iters)):
        sums = np.zeros((k, d), dtype=np.float64)
        counts = np.zeros(k, dtype=np.int64)
        for lo in range(0, n, chunk_size):
            hi = min(n, lo + chunk_size)
            xb = x[lo:hi]
            sims = xb @ centroids.T
            lbl = np.argmax(sims, axis=1).astype(np.int32)
            labels[lo:hi] = lbl
            # Accumulate per cluster
            np.add.at(sums, lbl, xb)
            counts += np.bincount(lbl, minlength=k)

        non_empty = counts > 0
        if np.any(non_empty):
            c_new = sums[non_empty].astype(np.float32)
            centroids[non_empty] = _normalize_rows(c_new)
        if not np.all(non_empty):
            # Re-seed empty clusters from random points to keep partition balanced
            empty_ids = np.flatnonzero(~non_empty)
            repl = rng.choice(n, size=len(empty_ids), replace=len(empty_ids) > n)
            centroids[empty_ids] = x[repl]

    # Final label assignment matching returned centroids
    for lo in range(0, n, chunk_size):
        hi = min(n, lo + chunk_size)
        labels[lo:hi] = np.argmax(x[lo:hi] @ centroids.T, axis=1).astype(np.int32)
    return centroids, labels


def _partition_indices_bounded(
    x: np.ndarray,
    indices: np.ndarray,
    max_items: int,
    target_items: int,
    max_fanout: int,
    kmeans_iters: int,
    rng: np.random.Generator,
) -> list[np.ndarray]:
    """Recursively partition `indices` on the unit sphere so EVERY group has `len <= max_items`."""
    n = len(indices)
    if n <= max_items:
        return [indices]

    k = max(2, min(max_fanout, 64, int(np.ceil(n / float(max(1, target_items))))))
    _, lbl = _spherical_kmeans(x[indices], k=k, iters=kmeans_iters, rng=rng)
    groups: list[np.ndarray] = []
    for c_id in range(k):
        sub = indices[lbl == c_id]
        if len(sub) > 0:
            groups.append(sub)

    # Safety valve for identical/degenerate vectors where k-means collapses to 1 cluster
    if len(groups) <= 1:
        mid = n // 2
        groups = [indices[:mid], indices[mid:]]

    out: list[np.ndarray] = []
    for g in groups:
        if len(g) <= max_items:
            out.append(g)
        else:
            out.extend(
                _partition_indices_bounded(
                    x=x,
                    indices=g,
                    max_items=max_items,
                    target_items=target_items,
                    max_fanout=max_fanout,
                    kmeans_iters=kmeans_iters,
                    rng=rng,
                )
            )
    return out


def _train_residual_pq(
    residuals: np.ndarray,
    pq_m: int,
    pq_k: int,
    iters: int,
    rng: np.random.Generator,
) -> np.ndarray:
    """Train a shared Residual PQ codebook `(pq_m, pq_k, d_sub)` in pure NumPy."""
    n, d = residuals.shape
    if d % pq_m != 0:
        raise ValueError(f"embed_dim={d} must be divisible by pq_m={pq_m}")
    d_sub = d // pq_m
    k_eff = min(pq_k, max(1, n))
    codebook = np.zeros((pq_m, pq_k, d_sub), dtype=np.float32)

    for m in range(pq_m):
        sub = residuals[:, m * d_sub : (m + 1) * d_sub].astype(np.float32, copy=False)
        init_idx = rng.choice(n, size=k_eff, replace=False)
        cent = sub[init_idx].copy()
        x_norm2 = np.sum(sub * sub, axis=1, keepdims=True)  # (N, 1)

        for _ in range(max(1, iters)):
            c_norm2 = np.sum(cent * cent, axis=1)[None, :]  # (1, K)
            dists = x_norm2 + c_norm2 - 2.0 * (sub @ cent.T)
            lbl = np.argmin(dists, axis=1)
            sums = np.zeros((k_eff, d_sub), dtype=np.float64)
            np.add.at(sums, lbl, sub)
            counts = np.bincount(lbl, minlength=k_eff)
            non_empty = counts > 0
            cent[non_empty] = (sums[non_empty] / counts[non_empty, None]).astype(np.float32)
            if not np.all(non_empty):
                empty_ids = np.flatnonzero(~non_empty)
                cent[empty_ids] = sub[rng.choice(n, size=len(empty_ids), replace=len(empty_ids) > n)]

        codebook[m, :k_eff] = cent
        if k_eff < pq_k:
            codebook[m, k_eff:] = cent[0]
    return codebook


def _encode_residual_pq(residuals: np.ndarray, codebook: np.ndarray) -> np.ndarray:
    """Encode `(N, D)` residuals into `(N, pq_m)` uint8 PQ codes."""
    n, d = residuals.shape
    pq_m, _, d_sub = codebook.shape
    codes = np.empty((n, pq_m), dtype=np.uint8)
    for m in range(pq_m):
        sub = residuals[:, m * d_sub : (m + 1) * d_sub]
        cent = codebook[m]  # (K, d_sub)
        c_norm2 = np.sum(cent * cent, axis=1)[None, :]  # (1, K)
        # argmin ||x - c||^2 == argmin (||c||^2 - 2 x.c)
        scores = c_norm2 - 2.0 * (sub @ cent.T)
        codes[:, m] = np.argmin(scores, axis=1).astype(np.uint8)
    return codes


# ---------------------------------------------------------------------------
# Binary Serialization Helpers (Zero-Copy SoA Alignment)
# ---------------------------------------------------------------------------


class _PackWriter:
    """Appends variable-size records into <= `pack_max_bytes` immutable binary pack files."""

    def __init__(self, out_dir: Path, prefix: str, pack_max_bytes: int) -> None:
        self.out_dir = out_dir
        self.prefix = prefix
        self.pack_max_bytes = pack_max_bytes
        self.pack_id = 0
        self._buf = bytearray()
        self.files: list[dict] = []

    def _flush(self) -> None:
        if not self._buf:
            return
        name = f"{self.prefix}_{self.pack_id:04d}.bin"
        path = self.out_dir / name
        data = bytes(self._buf)
        path.write_bytes(data)
        self.files.append(
            {
                "pack_id": self.pack_id,
                "path": name,
                "size_bytes": len(data),
                "sha256": hashlib.sha256(data).hexdigest(),
            }
        )
        self.pack_id += 1
        self._buf.clear()

    def append(self, payload: bytes) -> tuple[int, int, int]:
        """Write `payload` and return `(pack_id, byte_offset, byte_length)`."""
        if self._buf and (len(self._buf) + len(payload) > self.pack_max_bytes):
            self._flush()
        offset = len(self._buf)
        self._buf.extend(payload)
        return self.pack_id, offset, len(payload)

    def finalize(self) -> list[dict]:
        self._flush()
        return self.files


def _deflate_raw(data: bytes, level: int = 6) -> bytes:
    return zlib.compress(data, level=level, wbits=-15)


def _inflate_raw(data: bytes) -> bytes:
    return zlib.decompress(data, wbits=-15)


def _pack_s2_4bit_sqrt(packed_i8: np.ndarray) -> bytes:
    """Pack `(T5, 28)` int8 Stage-2 track into `(T5, 14)` uint8 nibbles.

    Uses sqrt companding on non-negative Bass/DLNCO (`[0..1] -> [0..15]`) to preserve
    low-energy harmonic bins, and biased signed 4-bit (`[-7..+7] + 8`) on onset flux.
    """
    bf = np.maximum(0.0, packed_i8[:, :12].astype(np.float32) * (1.0 / 127.0))
    df = np.maximum(0.0, packed_i8[:, 12:24].astype(np.float32) * (1.0 / 127.0))
    b = np.clip(np.rint(np.sqrt(bf) * 15.0), 0, 15).astype(np.uint8)
    d = np.clip(np.rint(np.sqrt(df) * 15.0), 0, 15).astype(np.uint8)
    o = np.clip(np.rint(packed_i8[:, 24:28] * (7.0 / 127.0)) + 8, 1, 15).astype(np.uint8)
    all4 = np.concatenate([b, d, o], axis=1)  # (T5, 28) in 0..15
    return np.ascontiguousarray((all4[:, 0::2] << 4) | all4[:, 1::2], dtype=np.uint8).tobytes()


def _unpack_s2_4bit_sqrt(buf: bytes, offset: int, n_frames: int, fps: float = 5.0) -> MultiSignalTrack:
    arr = np.frombuffer(buf, dtype=np.uint8, count=n_frames * 14, offset=offset).reshape(n_frames, 14)
    all4 = np.empty((n_frames, 28), dtype=np.uint8)
    all4[:, 0::2] = arr >> 4
    all4[:, 1::2] = arr & 0x0F
    b = (all4[:, :12].astype(np.float32) * (1.0 / 15.0)) ** 2
    b /= np.linalg.norm(b, axis=1, keepdims=True) + 1e-6
    d = (all4[:, 12:24].astype(np.float32) * (1.0 / 15.0)) ** 2
    d /= np.linalg.norm(d, axis=1, keepdims=True) + 1e-6
    o = (all4[:, 24:28].astype(np.float32) - 8.0) * (4.0 / 7.0)
    return MultiSignalTrack(
        bass_chroma=b,
        cens_chroma=np.empty((n_frames, 12), dtype=np.float32),
        dlnco=d,
        onset_flux=o,
        fps=fps,
    )


def _serialize_leaf(
    leaf_id: int,
    song_ids: np.ndarray,
    offsets_s: np.ndarray,
    codes: np.ndarray,
    arr_local: np.ndarray,
    ref_hub_q: np.ndarray,
    compress: bool = True,
    deflate_level: int = 6,
) -> bytes:
    """Serialize one Stage-1 leaf page (`<= 64 KB` uncompressed, sorted SoA, optional deflate-raw)."""
    n = int(len(song_ids))
    o_ds = np.clip(np.rint(offsets_s * 10.0), 0, 65535).astype("<u2")
    if n > 1:
        order = np.lexsort((o_ds, arr_local, song_ids))
        song_ids = song_ids[order]
        o_ds = o_ds[order]
        codes = codes[order]
        arr_local = arr_local[order]
        ref_hub_q = ref_hub_q[order]

    s_arr = np.ascontiguousarray(song_ids, dtype="<u4")
    c_arr = np.ascontiguousarray(codes, dtype=np.uint8)
    a_arr = np.ascontiguousarray(arr_local, dtype=np.uint8)
    h_arr = np.ascontiguousarray(ref_hub_q, dtype=np.uint8)
    body = s_arr.tobytes() + o_ds.tobytes() + c_arr.tobytes() + a_arr.tobytes() + h_arr.tobytes()

    flags = 0
    if compress and n > 0:
        comp = _deflate_raw(body, level=deflate_level)
        if len(comp) < len(body):
            body = comp
            flags |= LEAF_FLAG_DEFLATE_RAW

    hdr = struct.pack(LEAF_HEADER_FMT, MAGIC_LEAF, n, leaf_id, flags)
    return hdr + body


def _parse_leaf(buf: bytes, pq_m: int) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """Parse an `LCLF` leaf page into `(song_ids, offsets_s, codes, arr_local, ref_hub_q)`."""
    magic, n, _, flags = struct.unpack_from(LEAF_HEADER_FMT, buf, 0)
    if magic != MAGIC_LEAF:
        raise ValueError(f"Invalid leaf magic: {magic!r}")
    if flags & LEAF_FLAG_DEFLATE_RAW:
        body = _inflate_raw(buf[LEAF_HEADER_SIZE:])
        pos = 0
    else:
        body = buf
        pos = LEAF_HEADER_SIZE
    song_ids = np.frombuffer(body, dtype="<u4", count=n, offset=pos)
    pos += 4 * n
    offsets_ds = np.frombuffer(body, dtype="<u2", count=n, offset=pos)
    pos += 2 * n
    codes = np.frombuffer(body, dtype=np.uint8, count=n * pq_m, offset=pos).reshape(n, pq_m)
    pos += n * pq_m
    arr_local = np.frombuffer(body, dtype=np.uint8, count=n, offset=pos)
    pos += n
    ref_hub_q = np.frombuffer(body, dtype=np.uint8, count=n, offset=pos)
    return song_ids, offsets_ds.astype(np.float32) * 0.1, codes, arr_local, ref_hub_q


def _serialize_route_node(
    level: int,
    node_id: int,
    pack_ids: np.ndarray,
    offsets: np.ndarray,
    lengths: np.ndarray,
    centroids_f32: np.ndarray,
) -> bytes:
    """Serialize one `LCRT` routing node (`<= branch_factor` children)."""
    k = int(len(pack_ids))
    hdr = struct.pack(ROUTE_HEADER_FMT, MAGIC_ROUTE, level, k, node_id, 0)
    p_arr = np.ascontiguousarray(pack_ids, dtype="<u4")
    o_arr = np.ascontiguousarray(offsets, dtype="<u4")
    l_arr = np.ascontiguousarray(lengths, dtype="<u4")
    c_q = np.ascontiguousarray(quantize_unit_int8(centroids_f32), dtype=np.int8)
    return hdr + p_arr.tobytes() + o_arr.tobytes() + l_arr.tobytes() + c_q.tobytes()


@dataclass(frozen=True)
class _RouteNode:
    level: int
    pack_ids: np.ndarray  # (K,) uint32
    offsets: np.ndarray  # (K,) uint32
    lengths: np.ndarray  # (K,) uint32
    centroids: np.ndarray  # (K, D) float32 L2-normalized


def _parse_route_node(buf: bytes, embed_dim: int) -> _RouteNode:
    magic, level, k, _, _ = struct.unpack_from(ROUTE_HEADER_FMT, buf, 0)
    if magic != MAGIC_ROUTE:
        raise ValueError(f"Invalid route node magic: {magic!r}")
    pos = ROUTE_HEADER_SIZE
    pack_ids = np.frombuffer(buf, dtype="<u4", count=k, offset=pos).copy()
    pos += 4 * k
    offsets = np.frombuffer(buf, dtype="<u4", count=k, offset=pos).copy()
    pos += 4 * k
    lengths = np.frombuffer(buf, dtype="<u4", count=k, offset=pos).copy()
    pos += 4 * k
    c_q = np.frombuffer(buf, dtype=np.int8, count=k * embed_dim, offset=pos).reshape(k, embed_dim)
    centroids = dequantize_unit_int8(c_q)
    return _RouteNode(level=level, pack_ids=pack_ids, offsets=offsets, lengths=lengths, centroids=centroids)


def _serialize_s2_song(
    song_idx: int,
    work: SongWork,
    arr_list: list[tuple[int, np.ndarray]],
    fps: float = 5.0,
    use_4bit: bool = True,
    compress: bool = True,
    deflate_level: int = 6,
    levels: list[tuple[int, int, int]] | None = None,
) -> bytes:
    """Serialize one cold `LCS2` per-song blob (metadata JSON + optional 4-bit Stage-2 + deflate-raw)."""
    meta_bytes = json.dumps(work.to_dict(embed=True), ensure_ascii=False, separators=(",", ":")).encode("utf-8")
    pad = (-len(meta_bytes)) % 4
    flags = S2_FLAG_4BIT_SQRT if use_4bit else 0

    body_parts = [meta_bytes, b"\x00" * pad]
    for arr_id, packed in arr_list:
        body_parts.append(struct.pack("<II", int(arr_id), int(len(packed))))
    for _, packed in arr_list:
        if use_4bit:
            body_parts.append(_pack_s2_4bit_sqrt(packed))
        else:
            body_parts.append(np.ascontiguousarray(packed, dtype=np.int8).tobytes())
    if levels and any(ln for _, _, ln in levels):
        flags |= S2_FLAG_LEVELS
        body_parts.extend(struct.pack("<III", *x) for x in levels)
    body = b"".join(body_parts)

    if compress:
        comp = _deflate_raw(body, level=deflate_level)
        if len(comp) < len(body):
            body = comp
            flags |= S2_FLAG_DEFLATE_RAW

    hdr = struct.pack(
        S2_HEADER_FMT,
        MAGIC_S2,
        song_idx,
        len(meta_bytes),
        len(arr_list),
        min(255, int(round(fps * 10.0))),
        flags,
    )
    return hdr + body


def _parse_s2_song(buf: bytes) -> SongBundle:
    magic, song_idx, meta_len, n_arrs, fps_x10, flags = struct.unpack_from(S2_HEADER_FMT, buf, 0)
    if magic != MAGIC_S2:
        raise ValueError(f"Invalid LCS2 magic: {magic!r}")
    fps = fps_x10 / 10.0
    if flags & S2_FLAG_DEFLATE_RAW:
        body = _inflate_raw(buf[S2_HEADER_SIZE:])
        pos = 0
    else:
        body = buf
        pos = S2_HEADER_SIZE

    work = SongWork.from_dict(json.loads(body[pos : pos + meta_len].decode("utf-8")))
    pos += meta_len + ((-meta_len) % 4)

    specs: list[tuple[int, int]] = []
    for _ in range(n_arrs):
        arr_id, n_frames = struct.unpack_from("<II", body, pos)
        pos += 8
        specs.append((int(arr_id), int(n_frames)))

    use_4bit = bool(flags & S2_FLAG_4BIT_SQRT)
    arrangements: dict[int, MultiSignalTrack] = {}
    arr_ids: dict[int, int] = {}
    for arr_local, (arr_id, n_frames) in enumerate(specs):
        if use_4bit:
            n_bytes = n_frames * 14
            arrangements[arr_local] = _unpack_s2_4bit_sqrt(body, pos, n_frames, fps=fps)
        else:
            n_bytes = n_frames * 28
            packed = np.frombuffer(body, dtype=np.int8, count=n_bytes, offset=pos).reshape(n_frames, 28)
            arrangements[arr_local] = unpack_multisignal_int8(packed, fps=fps)
        pos += n_bytes
        arr_ids[arr_local] = arr_id
    levels: dict[int, tuple[int, int, int]] = {}
    if flags & S2_FLAG_LEVELS:
        for arr_local in range(n_arrs):
            pid, off, ln = struct.unpack_from("<III", body, pos + 12 * arr_local)
            if ln:
                levels[arr_local] = (pid, off, ln)
    return SongBundle(song_idx=song_idx, work=work, arrangements=arrangements, arr_ids=arr_ids, levels=levels)


# ---------------------------------------------------------------------------
# Builder: ExternalVectorDB -> Partitioned Static HTTP DB
# ---------------------------------------------------------------------------


def build_http_db(
    db: ExternalVectorDB,
    catalog: SongCatalog,
    output_dir: str | Path,
    config: HttpDBConfig | None = None,
    version_tag: str = "dev",
) -> dict:
    """Convert an `ExternalVectorDB` + `SongCatalog` into a partitioned HTTP-ready Acoustic B+Tree.

    Returns the written `manifest.json` dictionary.
    """
    cfg = config or HttpDBConfig()
    out_dir = Path(output_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    t0 = time.perf_counter()
    rng = np.random.default_rng(cfg.seed)

    if not db._q_embs:
        raise ValueError("Cannot export an empty ExternalVectorDB")

    q_all = np.concatenate(db._q_embs, axis=0)
    s_all = np.concatenate(db._row_sids, axis=0).astype(np.uint32)
    a_all = np.concatenate(db._row_aids, axis=0).astype(np.int32)
    o_all = np.concatenate(db._row_offs, axis=0).astype(np.float32)

    n_shingles, embed_dim = q_all.shape
    n_songs = len(db._song_ids)
    embs = dequantize_unit_int8(q_all)  # (N, D) float32 unit vectors

    # Build deterministic per-song arrangement lists (mapping global arr_id -> local 0..k-1)
    song_arr_ids: list[list[int]] = [[] for _ in range(n_songs)]
    arr_global_to_local: dict[int, int] = {}
    for sid_i, aid_i in zip(s_all.tolist(), a_all.tolist()):
        if aid_i not in arr_global_to_local:
            arr_list = song_arr_ids[sid_i]
            arr_global_to_local[aid_i] = min(255, len(arr_list))
            arr_list.append(aid_i)
    arr_local_all = np.array([arr_global_to_local[int(a)] for a in a_all], dtype=np.uint8)

    # 1. Fixed CSLS cohort (O(1) size forever) and quantized ref_hub per shingle
    cohort_n = min(cfg.cohort_size, n_shingles)
    cohort_idx = rng.choice(n_shingles, size=cohort_n, replace=False)
    cohort_q = q_all[cohort_idx].copy()
    cohort_f32 = dequantize_unit_int8(cohort_q)
    csls_k = min(cfg.csls_k, cohort_n)

    ref_hub = np.empty(n_shingles, dtype=np.float32)
    for lo in range(0, n_shingles, 8192):
        hi = min(n_shingles, lo + 8192)
        sims = embs[lo:hi] @ cohort_f32.T
        if csls_k < cohort_n:
            top_s = np.partition(sims, -csls_k, axis=1)[:, -csls_k:]
        else:
            top_s = sims
        ref_hub[lo:hi] = top_s.mean(axis=1)

    hub_min = float(ref_hub.min())
    hub_max = float(ref_hub.max())
    if hub_max <= hub_min + 1e-6:
        hub_max = hub_min + 1.0
    ref_hub_q = np.clip(np.rint((ref_hub - hub_min) / (hub_max - hub_min) * 255.0), 0, 255).astype(np.uint8)

    # 2. Partition Stage-1 shingles into bounded Acoustic B+Tree leaves
    max_leaf_items = cfg.max_leaf_items
    target_leaf_items = max(16, int(max_leaf_items * 0.65))
    all_idx = np.arange(n_shingles, dtype=np.int32)
    leaf_groups = _partition_indices_bounded(
        x=embs,
        indices=all_idx,
        max_items=max_leaf_items,
        target_items=target_leaf_items,
        max_fanout=cfg.branch_factor,
        kmeans_iters=cfg.kmeans_iters,
        rng=rng,
    )

    # Optional Voronoi boundary replication (boosts nprobe=1..2 recall at 0 extra client RAM)
    replicated_count = 0
    if cfg.boundary_ratio is not None and 0.0 < cfg.boundary_ratio < 1.0 and len(leaf_groups) >= 2:
        init_centroids = np.stack([embs[g].mean(axis=0) for g in leaf_groups], axis=0)
        init_centroids = _normalize_rows(init_centroids)
        extra_per_leaf: list[list[int]] = [[] for _ in range(len(leaf_groups))]
        for lo in range(0, n_shingles, 8192):
            hi = min(n_shingles, lo + 8192)
            sims = embs[lo:hi] @ init_centroids.T
            top2_idx = np.argpartition(sims, -2, axis=1)[:, -2:]
            row_ar = np.arange(hi - lo)
            s_a = sims[row_ar, top2_idx[:, 0]]
            s_b = sims[row_ar, top2_idx[:, 1]]
            swap = s_b > s_a
            c1 = np.where(swap, top2_idx[:, 1], top2_idx[:, 0])
            c2 = np.where(swap, top2_idx[:, 0], top2_idx[:, 1])
            s1 = np.where(swap, s_b, s_a)
            s2 = np.where(swap, s_a, s_b)
            near = (s1 > 0.0) & (s2 >= cfg.boundary_ratio * s1)
            for local_i in np.flatnonzero(near).tolist():
                leaf2 = int(c2[local_i])
                extra_per_leaf[leaf2].append(lo + local_i)

        merged_leaves: list[np.ndarray] = []
        for g, extra in zip(leaf_groups, extra_per_leaf):
            if extra:
                # Deduplicate in case a shingle already landed in leaf2
                combined = np.unique(np.concatenate([g, np.array(extra, dtype=np.int32)]))
                replicated_count += len(combined) - len(g)
            else:
                combined = g
            if len(combined) <= max_leaf_items:
                merged_leaves.append(combined)
            else:
                merged_leaves.extend(
                    _partition_indices_bounded(
                        x=embs,
                        indices=combined,
                        max_items=max_leaf_items,
                        target_items=target_leaf_items,
                        max_fanout=cfg.branch_factor,
                        kmeans_iters=cfg.kmeans_iters,
                        rng=rng,
                    )
                )
        leaf_groups = merged_leaves

    n_leaves = len(leaf_groups)
    leaf_centroids = _normalize_rows(np.stack([embs[g].mean(axis=0) for g in leaf_groups], axis=0))

    # 3. Train shared Residual PQ32x256 codebook relative to leaf centroids
    total_entries = sum(len(g) for g in leaf_groups)
    sample_target = min(cfg.pq_train_samples, total_entries)
    res_samples: list[np.ndarray] = []
    for li, g in enumerate(leaf_groups):
        take = max(1, int(round(sample_target * (len(g) / float(total_entries)))))
        take = min(take, len(g))
        pick = rng.choice(g, size=take, replace=False) if take < len(g) else g
        res_samples.append(embs[pick] - leaf_centroids[li : li + 1])
    res_train = np.concatenate(res_samples, axis=0)
    if len(res_train) > cfg.pq_train_samples:
        res_train = res_train[rng.choice(len(res_train), size=cfg.pq_train_samples, replace=False)]
    codebook = _train_residual_pq(res_train, pq_m=cfg.pq_m, pq_k=cfg.pq_k, iters=cfg.pq_iters, rng=rng)

    # 4. Serialize Stage-1 leaves into <= pack_max_bytes pack files
    leaf_writer = _PackWriter(out_dir, "s1_leaf_pack", cfg.pack_max_bytes)
    cur_pack_ids = np.empty(n_leaves, dtype=np.uint32)
    cur_offsets = np.empty(n_leaves, dtype=np.uint32)
    cur_lengths = np.empty(n_leaves, dtype=np.uint32)
    cur_centroids = leaf_centroids
    max_observed_leaf_bytes = 0

    for li, g in enumerate(leaf_groups):
        residuals = embs[g] - leaf_centroids[li : li + 1]
        codes = _encode_residual_pq(residuals, codebook)
        payload = _serialize_leaf(
            leaf_id=li,
            song_ids=s_all[g],
            offsets_s=o_all[g],
            codes=codes,
            arr_local=arr_local_all[g],
            ref_hub_q=ref_hub_q[g],
            compress=cfg.compress_leaves,
            deflate_level=cfg.deflate_level,
        )
        max_observed_leaf_bytes = max(max_observed_leaf_bytes, len(payload))
        pid, off, ln = leaf_writer.append(payload)
        cur_pack_ids[li] = pid
        cur_offsets[li] = off
        cur_lengths[li] = ln
    leaf_packs = leaf_writer.finalize()

    # 5. Build bottom-up internal Acoustic B+Tree routing levels until <= branch_factor remain
    level = 0
    route_levels_manifest: dict[str, list[dict]] = {}
    while len(cur_centroids) > cfg.branch_factor:
        node_indices = np.arange(len(cur_centroids), dtype=np.int32)
        groups = _partition_indices_bounded(
            x=cur_centroids,
            indices=node_indices,
            max_items=cfg.branch_factor,
            target_items=max(8, int(cfg.branch_factor * 0.75)),
            max_fanout=cfg.branch_factor,
            kmeans_iters=cfg.kmeans_iters,
            rng=rng,
        )
        route_writer = _PackWriter(out_dir, f"s1_l{level}_pack", cfg.pack_max_bytes)
        nxt_pack_ids = np.empty(len(groups), dtype=np.uint32)
        nxt_offsets = np.empty(len(groups), dtype=np.uint32)
        nxt_lengths = np.empty(len(groups), dtype=np.uint32)
        nxt_centroids = np.empty((len(groups), embed_dim), dtype=np.float32)

        for ni, g in enumerate(groups):
            payload = _serialize_route_node(
                level=level,
                node_id=ni,
                pack_ids=cur_pack_ids[g],
                offsets=cur_offsets[g],
                lengths=cur_lengths[g],
                centroids_f32=cur_centroids[g],
            )
            pid, off, ln = route_writer.append(payload)
            nxt_pack_ids[ni] = pid
            nxt_offsets[ni] = off
            nxt_lengths[ni] = ln
            nxt_centroids[ni] = cur_centroids[g].mean(axis=0)

        route_levels_manifest[str(level)] = route_writer.finalize()
        cur_pack_ids = nxt_pack_ids
        cur_offsets = nxt_offsets
        cur_lengths = nxt_lengths
        cur_centroids = _normalize_rows(nxt_centroids)
        level += 1

    tree_depth = level + 1
    root_bytes = _serialize_route_node(
        level=level,
        node_id=0,
        pack_ids=cur_pack_ids,
        offsets=cur_offsets,
        lengths=cur_lengths,
        centroids_f32=cur_centroids,
    )

    # 6. Write fixed-size s1_meta.bin (pinned O(1) startup blob)
    meta_hdr = struct.pack(
        META_HEADER_FMT,
        MAGIC_META,
        1,
        embed_dim,
        cfg.pq_m,
        cfg.pq_k,
        cohort_n,
        tree_depth,
        csls_k,
        hub_min,
        hub_max,
        len(root_bytes),
    )
    meta_bytes = (
        meta_hdr
        + np.ascontiguousarray(codebook, dtype="<f4").tobytes()
        + np.ascontiguousarray(cohort_q, dtype=np.int8).tobytes()
        + root_bytes
    )
    meta_path = out_dir / "s1_meta.bin"
    meta_path.write_bytes(meta_bytes)

    # 7. Write cold Stage-2 + embedded SongWork metadata packs + s2_dir.bin
    # Band-level rows sit in their own packs: every candidate's song blob is read, but only a followed song needs its rows.
    s2_writer = _PackWriter(out_dir, "s2_pack", cfg.pack_max_bytes)
    lv_writer = _PackWriter(out_dir, "s2_lv_pack", cfg.pack_max_bytes)
    s2_dir_entries = np.empty((n_songs, 3), dtype="<u4")
    total_s2_arrs = 0

    for song_idx, song_uuid in enumerate(db._song_ids):
        work = catalog.get(song_uuid)
        if work is None:
            work = SongWork(id=song_uuid)
        arrs_packed: list[tuple[int, np.ndarray]] = []
        for aid in song_arr_ids[song_idx]:
            packed = db._s2_tracks.get(aid)
            if packed is not None:
                arrs_packed.append((aid, packed))
                total_s2_arrs += 1
        rows = [db._level_rows.get(aid) for aid, _ in arrs_packed]
        blob = _serialize_s2_song(
            song_idx=song_idx,
            work=work,
            arr_list=arrs_packed,
            fps=5.0,
            use_4bit=cfg.stage2_4bit,
            compress=cfg.compress_stage2,
            deflate_level=cfg.deflate_level,
            levels=[(0, 0, 0) if x is None else lv_writer.append(x.tobytes()) for x in rows],
        )
        pid, off, ln = s2_writer.append(blob)
        s2_dir_entries[song_idx] = (pid, off, ln)

    s2_packs = s2_writer.finalize()
    lv_packs = lv_writer.finalize()
    s2_dir_bytes = s2_dir_entries.tobytes()
    s2_dir_path = out_dir / "s2_dir.bin"
    s2_dir_path.write_bytes(s2_dir_bytes)

    total_s1_bytes = (
        len(meta_bytes)
        + sum(p["size_bytes"] for p in leaf_packs)
        + sum(p["size_bytes"] for lv in route_levels_manifest.values() for p in lv)
    )
    total_s2_bytes = len(s2_dir_bytes) + sum(p["size_bytes"] for p in s2_packs + lv_packs)
    total_bytes = total_s1_bytes + total_s2_bytes

    manifest = {
        "format": FORMAT_VERSION,
        "version": version_tag,
        **({"model_id": db.model_id} if getattr(db, "model_id", None) else {}),
        **({"s1_map": [db.s1_scale, db.s1_offset]} if (db.s1_scale, db.s1_offset) != (1.0, 0.0) else {}),
        "built_at_epoch": int(time.time()),
        "build_seconds": round(time.perf_counter() - t0, 2),
        "stats": {
            "songs": n_songs,
            "unique_shingles": n_shingles,
            "indexed_entries": total_entries,
            "replicated_boundary_entries": replicated_count,
            "stage2_arrangements": total_s2_arrs,
            "embed_dim": embed_dim,
            "pq_m": cfg.pq_m,
            "pq_k": cfg.pq_k,
            "cohort_size": cohort_n,
            "csls_k": csls_k,
            "tree_depth": tree_depth,
            "branch_factor": cfg.branch_factor,
            "leaf_count": n_leaves,
            "leaf_max_bytes": cfg.leaf_max_bytes,
            "max_observed_leaf_bytes": max_observed_leaf_bytes,
            "compress_leaves": cfg.compress_leaves,
            "stage2_4bit": cfg.stage2_4bit,
            "compress_stage2": cfg.compress_stage2,
            "stage1_total_bytes": total_s1_bytes,
            "stage2_total_bytes": total_s2_bytes,
            "total_bytes": total_bytes,
            "fits_github_pages_1gb": total_bytes <= GH_PAGES_WARN_BYTES,
        },
        "files": {
            "s1_meta": {
                "path": "s1_meta.bin",
                "size_bytes": len(meta_bytes),
                "sha256": hashlib.sha256(meta_bytes).hexdigest(),
            },
            "s1_leaf_packs": leaf_packs,
            "s1_route_packs": route_levels_manifest,
            "s2_dir": {
                "path": "s2_dir.bin",
                "size_bytes": len(s2_dir_bytes),
                "record_bytes": S2_DIR_RECORD_SIZE,
                "page_songs": S2_DIR_PAGE_SONGS,
                "sha256": hashlib.sha256(s2_dir_bytes).hexdigest(),
            },
            "s2_packs": s2_packs,
            **({"s2_lv_packs": lv_packs} if lv_packs else {}),
        },
        "origins": {
            "stage1_leaf": list(cfg.stage1_leaf_origins),
            "stage1_route": list(cfg.stage1_route_origins),
            "stage2": list(cfg.stage2_origins),
        },
    }
    (out_dir / "manifest.json").write_text(json.dumps(manifest, indent=2, ensure_ascii=False) + "\n", encoding="utf-8")
    return manifest


# ---------------------------------------------------------------------------
# Reader: Local Disk or Static HTTP (GitHub Pages / R2 / S3)
# ---------------------------------------------------------------------------


class _BoundedLRU:
    """Fixed-capacity LRU cache tracking exact payload bytes."""

    def __init__(self, max_items: int) -> None:
        self.max_items = max(0, int(max_items))
        self._items: OrderedDict = OrderedDict()
        self._sizes: dict = {}
        self.total_bytes = 0

    def get(self, key):
        if self.max_items == 0 or key not in self._items:
            return None
        self._items.move_to_end(key)
        return self._items[key]

    def put(self, key, value, size_bytes: int) -> None:
        if self.max_items == 0:
            return
        if key in self._items:
            self.total_bytes -= self._sizes[key]
            self._items.move_to_end(key)
        self._items[key] = value
        self._sizes[key] = size_bytes
        self.total_bytes += size_bytes
        while len(self._items) > self.max_items:
            old_k, _ = self._items.popitem(last=False)
            self.total_bytes -= self._sizes.pop(old_k, 0)

    def __len__(self) -> int:
        return len(self._items)


class HttpVectorDB:
    """Client for a partitioned Acoustic B+Tree over static HTTP Range.

    By default every byte range read is kept, still compressed, so nothing is downloaded twice and RAM grows up to
    the size of the DB. With `keep_reads=False` RAM stays O(1) and evicted pages are downloaded again.
    """

    def __init__(
        self,
        source: str | Path,
        route_cache_pages: int = 16,
        leaf_cache_pages: int = 8,
        s2_dir_cache_pages: int = 16,
        s2_song_cache_items: int = 32,
        timeout: float = 15.0,
        keep_reads: bool = True,
    ) -> None:
        self._kept: dict[tuple[str, int, int], bytes] | None = {} if keep_reads else None
        src_str = str(source)
        if src_str.startswith(("http://", "https://")):
            self.transport: RangeTransport = HttpRangeTransport(src_str, timeout=timeout)
        else:
            self.transport = LocalRangeTransport(src_str)

        self.manifest: dict = json.loads(self.transport.read_full("manifest.json").decode("utf-8"))
        if self.manifest.get("format") != FORMAT_VERSION:
            raise ValueError(f"Unsupported manifest format: {self.manifest.get('format')!r}")

        meta_buf = self.transport.read_full(self.manifest["files"]["s1_meta"]["path"])
        (
            magic,
            _ver,
            embed_dim,
            pq_m,
            pq_k,
            cohort_n,
            tree_depth,
            csls_k,
            hub_min,
            hub_max,
            root_len,
        ) = struct.unpack_from(META_HEADER_FMT, meta_buf, 0)
        if magic != MAGIC_META:
            raise ValueError(f"Invalid s1_meta.bin magic: {magic!r}")

        self.embed_dim = int(embed_dim)
        self.pq_m = int(pq_m)
        self.pq_k = int(pq_k)
        self.d_sub = self.embed_dim // self.pq_m
        self.tree_depth = int(tree_depth)
        self.csls_k = int(csls_k)
        self.hub_min = float(hub_min)
        self.hub_max = float(hub_max)
        self.hub_scale = (self.hub_max - self.hub_min) / 255.0

        pos = META_HEADER_SIZE
        cb_count = self.pq_m * self.pq_k * self.d_sub
        self.codebook = np.frombuffer(meta_buf, dtype="<f4", count=cb_count, offset=pos).reshape(
            self.pq_m, self.pq_k, self.d_sub
        ).copy()
        pos += cb_count * 4
        cohort_q = np.frombuffer(meta_buf, dtype=np.int8, count=cohort_n * self.embed_dim, offset=pos).reshape(
            cohort_n, self.embed_dim
        )
        self.cohort = dequantize_unit_int8(cohort_q)
        pos += cohort_n * self.embed_dim
        self.root = _parse_route_node(meta_buf[pos : pos + root_len], self.embed_dim)

        self._meta_ram_bytes = self.codebook.nbytes + self.cohort.nbytes + self.root.centroids.nbytes + 16_384
        self._route_cache = _BoundedLRU(route_cache_pages)
        self._leaf_cache = _BoundedLRU(leaf_cache_pages)
        self._s2_dir_cache = _BoundedLRU(s2_dir_cache_pages)
        self._s2_cache = _BoundedLRU(s2_song_cache_items)
        self._n_songs = int(self.manifest["stats"]["songs"])
        # reported raw_score = scale * score + offset, as in ExternalVectorDB; ranking uses the unmapped score
        self.s1_scale, self.s1_offset = self.manifest.get("s1_map", (1.0, 0.0))

    def close(self) -> None:
        self.transport.close()

    def __enter__(self) -> HttpVectorDB:
        return self

    def __exit__(self, *args) -> None:
        self.close()

    def _read_range(self, rel_path: str, start: int, length: int, base_url: str | None = None) -> bytes:
        if self._kept is None:
            return self.transport.read_range(rel_path, start, length, base_url=base_url)
        key = (rel_path, start, length)
        if key not in self._kept:
            self._kept[key] = self.transport.read_range(rel_path, start, length, base_url=base_url)
        return self._kept[key]

    def _origin_for_pack(self, kind: str, pack_id: int) -> str | None:
        rules = self.manifest.get("origins", {}).get(kind, [])
        for rule in rules:
            if pack_id <= int(rule["max_pack"]):
                return str(rule["base_url"])
        return None

    def _fetch_route_node(self, level: int, pack_id: int, offset: int, length: int) -> _RouteNode:
        key = (level, pack_id, offset)
        cached = self._route_cache.get(key)
        if cached is not None:
            self.transport.stats.cache_hits += 1
            return cached
        self.transport.stats.cache_misses += 1
        rel = f"s1_l{level}_pack_{pack_id:04d}.bin"
        raw = self._read_range(rel, offset, length, base_url=self._origin_for_pack("stage1_route", pack_id))
        node = _parse_route_node(raw, self.embed_dim)
        self._route_cache.put(key, node, len(raw) + node.centroids.nbytes)
        return node

    def _fetch_leaf(self, pack_id: int, offset: int, length: int) -> bytes:
        key = (pack_id, offset)
        cached = self._leaf_cache.get(key)
        if cached is not None:
            self.transport.stats.cache_hits += 1
            return cached
        self.transport.stats.cache_misses += 1
        rel = f"s1_leaf_pack_{pack_id:04d}.bin"
        raw = self._read_range(rel, offset, length, base_url=self._origin_for_pack("stage1_leaf", pack_id))
        self._leaf_cache.put(key, raw, len(raw))
        return raw

    def _route_to_leaves(
        self,
        q_vec: np.ndarray,
        nprobe: int,
        internal_nprobe: int | None = None,
    ) -> list[tuple[int, int, int, float]]:
        """Walk the Acoustic B+Tree from L0 root down to top-`nprobe` leaf pointers.

        Returns list of `(pack_id, offset, length, centroid_sim)`.
        """
        beam_internal = internal_nprobe if internal_nprobe is not None else max(2, nprobe)
        nodes: list[_RouteNode] = [self.root]

        while nodes[0].level > 0:
            scored_children: list[tuple[float, int, int, int, int]] = []
            for node in nodes:
                sims = node.centroids @ q_vec
                k_take = min(beam_internal, len(sims))
                top_i = np.argpartition(sims, -k_take)[-k_take:] if k_take < len(sims) else np.arange(len(sims))
                for idx in top_i.tolist():
                    scored_children.append(
                        (
                            float(sims[idx]),
                            node.level - 1,
                            int(node.pack_ids[idx]),
                            int(node.offsets[idx]),
                            int(node.lengths[idx]),
                        )
                    )
            scored_children.sort(key=lambda t: t[0], reverse=True)
            nodes = [
                self._fetch_route_node(lv, pid, off, ln)
                for _, lv, pid, off, ln in scored_children[:beam_internal]
            ]

        # Level-0 nodes point directly to Stage-1 leaves
        leaf_cands: list[tuple[float, int, int, int]] = []
        for node in nodes:
            sims = node.centroids @ q_vec
            k_take = min(nprobe, len(sims))
            top_i = np.argpartition(sims, -k_take)[-k_take:] if k_take < len(sims) else np.arange(len(sims))
            for idx in top_i.tolist():
                leaf_cands.append(
                    (
                        float(sims[idx]),
                        int(node.pack_ids[idx]),
                        int(node.offsets[idx]),
                        int(node.lengths[idx]),
                    )
                )
        leaf_cands.sort(key=lambda t: t[0], reverse=True)
        return [(pid, off, ln, sim) for sim, pid, off, ln in leaf_cands[:nprobe]]

    def search_stage1(
        self,
        query_embs: np.ndarray,
        query_offsets_s: np.ndarray,
        nprobe: int = 8,
        top_k: int = 8,
        offset_tol_s: float = 2.0,
        top_shingles_per_hop: int = 15,
        max_buckets: int = 512,
    ) -> list[Stage1Candidate]:
        """Multi-Hop Single-Probe Voting with RawCos + CSLS union."""
        qe = _normalize_rows(np.asarray(query_embs, dtype=np.float32))
        qo = np.asarray(query_offsets_s, dtype=np.float32)
        m_hops = len(qe)
        if m_hops == 0:
            return []

        # Query hubness against fixed 256 KB cohort
        q_coh = qe @ self.cohort.T
        k_c = min(self.csls_k, len(self.cohort))
        q_hub = (np.partition(q_coh, -k_c, axis=1)[:, -k_c:] if k_c < len(self.cohort) else q_coh).mean(axis=1)

        # Precompute PQ32 lookup tables for all M hops: (M, pq_m, pq_k)
        luts = np.einsum("mnd,nkd->mnk", qe.reshape(m_hops, self.pq_m, self.d_sub), self.codebook)
        m_arange = np.arange(self.pq_m)[None, :]

        # Fixed-size diagonal accumulators for RawCos and CSLS
        raw_buckets: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}
        csls_buckets: dict[tuple[int, int, int], dict[int, tuple[float, float]]] = {}

        def _accumulate(
            buckets: dict[tuple[int, int, int], dict[int, tuple[float, float]]],
            hop_m: int,
            q_off: float,
            hits: list[tuple[float, int, int, float]],
        ) -> None:
            for sc, sid, arr_l, r_off in hits:
                delta = r_off - q_off
                b = int(round(delta / offset_tol_s))
                for nb in (b - 1, b, b + 1):
                    d = buckets.setdefault((sid, arr_l, nb), {})
                    if hop_m not in d or sc > d[hop_m][0]:
                        d[hop_m] = (sc, delta)
            # Enforce strict O(1) bucket table cap
            if len(buckets) > max_buckets * 2:
                ranked_keys = sorted(
                    buckets.keys(),
                    key=lambda k: (len(buckets[k]), max(v[0] for v in buckets[k].values())),
                    reverse=True,
                )[:max_buckets]
                keep = set(ranked_keys)
                for k in list(buckets.keys()):
                    if k not in keep:
                        del buckets[k]

        for m in range(m_hops):
            leaves = self._route_to_leaves(qe[m], nprobe=nprobe)
            q_off = float(qo[m])
            lut_m = luts[m]
            qh_m = float(q_hub[m])

            # Deduplicate identical shingles if boundary replication hits across 2 leaves
            hop_best_raw: dict[tuple[int, int, int], tuple[float, float]] = {}
            hop_best_csls: dict[tuple[int, int, int], tuple[float, float]] = {}

            for pid, off, ln, c_sim in leaves:
                leaf_buf = self._fetch_leaf(pid, off, ln)
                sids, offs_s, codes, arrs, hub_q = _parse_leaf(leaf_buf, self.pq_m)
                if len(sids) == 0:
                    continue
                raw_sc = c_sim + lut_m[m_arange, codes].sum(axis=1)
                r_hub = self.hub_min + hub_q.astype(np.float32) * self.hub_scale
                csls_sc = raw_sc - 0.4 * (qh_m + r_hub)

                k_take = min(top_shingles_per_hop, len(sids))
                top_r = np.argpartition(raw_sc, -k_take)[-k_take:] if k_take < len(sids) else np.arange(len(sids))
                top_c = np.argpartition(csls_sc, -k_take)[-k_take:] if k_take < len(sids) else np.arange(len(sids))

                for idx in top_r.tolist():
                    sid = int(sids[idx])
                    arr_l = int(arrs[idx])
                    r_off = float(offs_s[idx])
                    key = (sid, arr_l, int(round(r_off * 10.0)))
                    sc = float(raw_sc[idx])
                    if key not in hop_best_raw or sc > hop_best_raw[key][0]:
                        hop_best_raw[key] = (sc, r_off)

                for idx in top_c.tolist():
                    sid = int(sids[idx])
                    arr_l = int(arrs[idx])
                    r_off = float(offs_s[idx])
                    key = (sid, arr_l, int(round(r_off * 10.0)))
                    sc = float(csls_sc[idx])
                    if key not in hop_best_csls or sc > hop_best_csls[key][0]:
                        hop_best_csls[key] = (sc, r_off)

            top_raw_hits = sorted(
                [(sc, sid, arr_l, r_off) for (sid, arr_l, _), (sc, r_off) in hop_best_raw.items()],
                key=lambda t: t[0],
                reverse=True,
            )[:top_shingles_per_hop]
            top_csls_hits = sorted(
                [(sc, sid, arr_l, r_off) for (sid, arr_l, _), (sc, r_off) in hop_best_csls.items()],
                key=lambda t: t[0],
                reverse=True,
            )[:top_shingles_per_hop]

            _accumulate(raw_buckets, m, q_off, top_raw_hits)
            _accumulate(csls_buckets, m, q_off, top_csls_hits)

        def _rank(buckets: dict[tuple[int, int, int], dict[int, tuple[float, float]]]):
            best: dict[int, tuple[float, int, float, int]] = {}
            for (sid, arr_l, _), per_hop in buckets.items():
                vals = sorted((v[0] for v in per_hop.values()), reverse=True)
                top3 = float(np.mean(vals[: min(3, len(vals))]))
                sc = 0.65 * top3 + 0.35 * (float(np.mean(vals)) * len(vals) / float(m_hops))
                off = float(np.median([v[1] for v in per_hop.values()]))
                if sid not in best or sc > best[sid][0]:
                    best[sid] = (sc, arr_l, off, len(vals))
            return sorted(best.items(), key=lambda kv: kv[1][0], reverse=True)

        r_raw = _rank(raw_buckets)
        r_csls = _rank(csls_buckets)
        raw_map = {sid: val for sid, val in r_raw}
        csls_map = {sid: val for sid, val in r_csls}

        seen: set[int] = set()
        out: list[Stage1Candidate] = []
        for lst in (r_raw[:top_k], r_csls[:top_k]):
            for sid, (sc, arr_l, off, inliers) in lst:
                if sid in seen:
                    continue
                seen.add(sid)
                r_sc = raw_map[sid][0] if sid in raw_map else sc
                c_sc = csls_map[sid][0] if sid in csls_map else sc
                out.append(
                    Stage1Candidate(
                        song_idx=sid,
                        arr_local=arr_l,
                        coarse_offset_s=off,
                        raw_score=self.s1_scale * r_sc + self.s1_offset,
                        csls_score=c_sc,
                        inliers=inliers,
                    )
                )
                if len(out) >= top_k:
                    break
            if len(out) >= top_k:
                break
        return out

    def _lookup_s2_dir(self, song_idx: int) -> tuple[int, int, int]:
        """Fetch `(pack_id, offset, length)` from paged `s2_dir.bin`."""
        if song_idx < 0 or song_idx >= self._n_songs:
            raise IndexError(f"song_idx {song_idx} out of range [0, {self._n_songs})")
        page_idx = song_idx // S2_DIR_PAGE_SONGS
        page_buf = self._s2_dir_cache.get(page_idx)
        if page_buf is None:
            self.transport.stats.cache_misses += 1
            start_song = page_idx * S2_DIR_PAGE_SONGS
            count = min(S2_DIR_PAGE_SONGS, self._n_songs - start_song)
            page_buf = self._read_range(
                self.manifest["files"]["s2_dir"]["path"],
                start_song * S2_DIR_RECORD_SIZE,
                count * S2_DIR_RECORD_SIZE,
            )
            self._s2_dir_cache.put(page_idx, page_buf, len(page_buf))
        else:
            self.transport.stats.cache_hits += 1
        local_i = song_idx - page_idx * S2_DIR_PAGE_SONGS
        pid, off, ln = struct.unpack_from("<III", page_buf, local_i * S2_DIR_RECORD_SIZE)
        return int(pid), int(off), int(ln)

    def fetch_song(self, song_idx: int) -> SongBundle:
        """Fetch a song's Stage-2 tracks + embedded `SongWork` metadata via HTTP Range."""
        cached = self._s2_cache.get(song_idx)
        if cached is not None:
            self.transport.stats.cache_hits += 1
            return cached
        self.transport.stats.cache_misses += 1
        pid, off, ln = self._lookup_s2_dir(song_idx)
        rel = f"s2_pack_{pid:04d}.bin"
        raw = self._read_range(rel, off, ln, base_url=self._origin_for_pack("stage2", pid))
        bundle = _parse_s2_song(raw)
        self._s2_cache.put(song_idx, bundle, len(raw))
        return bundle

    def fetch_levels(self, song_idx: int, arr_local: int) -> np.ndarray | None:
        """One arrangement's packed band-level rows (`position.unpack_rows`), or None when the DB has none for it."""
        ref = self.fetch_song(song_idx).levels.get(arr_local)
        if ref is None:
            return None
        pid, off, ln = ref
        raw = self._read_range(f"s2_lv_pack_{pid:04d}.bin", off, ln, base_url=self._origin_for_pack("stage2", pid))
        return np.frombuffer(raw, np.uint8).reshape(-1, 3)

    def detect_window(
        self,
        query_embs: np.ndarray,
        query_offsets_s: np.ndarray,
        query_signal: MultiSignalTrack,
        nprobe: int = 8,
        top_k: int = 8,
        search_radius_s: float = 10.0,
    ) -> list[HttpDetectionCandidate]:
        """End-to-end Stage-1 search + Stage-2 FFT verification over HTTP."""
        cands = self.search_stage1(query_embs, query_offsets_s, nprobe=nprobe, top_k=top_k)
        scored: list[HttpDetectionCandidate] = []
        for c in cands:
            bundle = self.fetch_song(c.song_idx)
            best_al = None
            best_arr_l = c.arr_local
            best_aid = bundle.arr_ids.get(c.arr_local, c.arr_local)
            for arr_l, r_sig in bundle.arrangements.items():
                use_off = c.coarse_offset_s if arr_l == c.arr_local else None
                al = align_multisignal_fft(
                    query_signal,
                    r_sig,
                    coarse_offset_s=use_off,
                    search_radius_s=search_radius_s,
                )
                if best_al is None or al.peak_zscore > best_al.peak_zscore:
                    best_al = al
                    best_arr_l = arr_l
                    best_aid = bundle.arr_ids.get(arr_l, arr_l)
            if best_al is not None:
                comb = 0.45 * c.raw_score + 0.45 * best_al.combined_score + 0.12 * best_al.peak_zscore
                scored.append(
                    HttpDetectionCandidate(
                        song_idx=c.song_idx,
                        work=bundle.work,
                        arr_local=best_arr_l,
                        arr_id=best_aid,
                        score=comb,
                        peak_zscore=best_al.peak_zscore,
                        stage1_score=c.raw_score,
                        offset_s=best_al.best_offset_s,
                        semitone=best_al.best_semitone,
                    )
                )
            else:
                scored.append(
                    HttpDetectionCandidate(
                        song_idx=c.song_idx,
                        work=bundle.work,
                        arr_local=c.arr_local,
                        arr_id=best_aid,
                        score=c.raw_score,
                        peak_zscore=0.0,
                        stage1_score=c.raw_score,
                        offset_s=c.coarse_offset_s,
                        semitone=0,
                    )
                )
        scored.sort(key=lambda x: x.score, reverse=True)
        return scored

    def memory_bytes(self) -> dict[str, int]:
        """Bytes held by the client; Stage-2 songs count at their compressed size. O(1) in the DB with `keep_reads=False`."""
        kept = sum(len(b) for b in self._kept.values()) if self._kept else 0
        total = (
            self._meta_ram_bytes
            + self._route_cache.total_bytes
            + (0 if self._kept else self._leaf_cache.total_bytes)  # the leaf LRU shares its buffers with the kept reads
            + self._s2_dir_cache.total_bytes
            + self._s2_cache.total_bytes
            + kept
        )
        return {
            "meta_pinned_bytes": self._meta_ram_bytes,
            "route_lru_bytes": self._route_cache.total_bytes,
            "leaf_lru_bytes": self._leaf_cache.total_bytes,
            "s2_dir_lru_bytes": self._s2_dir_cache.total_bytes,
            "s2_song_lru_bytes": self._s2_cache.total_bytes,
            "kept_read_bytes": kept,
            "total_resident_bytes": total,
        }

    def transport_stats(self) -> TransportStats:
        return self.transport.stats
