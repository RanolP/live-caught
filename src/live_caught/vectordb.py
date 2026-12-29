"""Compact external INT8 shingle vector DB keyed by canonical UUIDv4 song IDs.

Designed for external-DB scalability:
  - 600 songs @ 2s hop, 128-d INT8 ~= 9.2 MB on disk and in RAM
  - Zero retraining to add/remove songs: just append (song_uuid, offsets, embeddings)
  - Supports streamer songbook filtering (`allowed_song_ids`) and open-set `null | RealEntry`
"""

from __future__ import annotations

from pathlib import Path
import numpy as np

from .catalog import SongCatalog
from .retrieval import RealDetectionResult, ShingleIndex
from .signals import MultiSignalTrack, align_multisignal_fft


def quantize_unit_int8(embs: np.ndarray) -> np.ndarray:
    """Quantize L2-normalized float32 embeddings [-1, 1] -> int8 [-127, 127]."""
    return np.clip(np.rint(embs * 127.0), -127, 127).astype(np.int8)


def dequantize_unit_int8(q_embs: np.ndarray) -> np.ndarray:
    """Dequantize int8 [-127, 127] -> L2-normalized float32."""
    x = q_embs.astype(np.float32) * (1.0 / 127.0)
    norms = np.linalg.norm(x, axis=1, keepdims=True) + 1e-6
    return x / norms


def pack_multisignal_int8(track: MultiSignalTrack) -> np.ndarray:
    """Pack (T5, 12+12+4 = 28) Stage-2 track (Bass + DLNCO + Onset Flux) into int8.

    Storage: 28 bytes/frame @ 5 fps = 140 bytes/sec (~28 KB per 200s track, or ~5-6 MB for 600 songs).
    """
    b = np.clip(np.rint(track.bass_chroma * 127.0), -127, 127).astype(np.int8)
    d = np.clip(np.rint(track.dlnco * 127.0), -127, 127).astype(np.int8)
    # Onset flux is zero-mean unit-variance; clip to [-4, +4] -> [-127, +127]
    o = np.clip(np.rint(track.onset_flux * (127.0 / 4.0)), -127, 127).astype(np.int8)
    return np.concatenate([b, d, o], axis=1)  # (T5, 28)


def unpack_multisignal_int8(packed: np.ndarray, fps: float = 5.0) -> MultiSignalTrack:
    """Unpack (T5, 28) int8 array back into MultiSignalTrack for FFT alignment."""
    b = packed[:, :12].astype(np.float32) * (1.0 / 127.0)
    d = packed[:, 12:24].astype(np.float32) * (1.0 / 127.0)
    o = packed[:, 24:28].astype(np.float32) * (4.0 / 127.0)
    # Placeholder empty cens_chroma (FFT Stage-2 uses Bass + DLNCO + Onset)
    c = np.empty((len(b), 12), dtype=np.float32)
    return MultiSignalTrack(bass_chroma=b, cens_chroma=c, dlnco=d, onset_flux=o, fps=fps)


class ExternalVectorDB:
    """External INT8 shingle + Stage-2 multi-signal vector store keyed by canonical UUIDv4 `song_id`.

    Supports storing multiple arrangements (original, official MR, karaoke MR,
    different keys/versions) under the same canonical UUIDv4 `song_id`.
    """

    def __init__(self, embed_dim: int = 128, model_id: str | None = None, dsp_version: str | None = None,
                 s1_scale: float = 1.0, s1_offset: float = 0.0) -> None:
        self.embed_dim = embed_dim
        self.model_id = model_id  # stamped by scripts/build_db.py; loading with another model id fails
        self.dsp_version = dsp_version
        # Stage-1 scores are reported as s1_scale * score + s1_offset, so every encoder shares the tracker's thresholds
        self.s1_scale, self.s1_offset = float(s1_scale), float(s1_offset)
        self._song_ids: list[str] = []  # unique UUIDv4s in table order
        self._sid_to_idx: dict[str, int] = {}
        self._next_arr_id: int = 0
        self._q_embs: list[np.ndarray] = []  # list of (n_i, D) int8
        self._row_sids: list[np.ndarray] = []  # list of (n_i,) int32
        self._row_aids: list[np.ndarray] = []  # list of (n_i,) int32 (arrangement id)
        self._row_offs: list[np.ndarray] = []  # list of (n_i,) float32
        # Compact INT8 Stage-2 tracks keyed by arrangement_id: (T5, 28) int8
        self._s2_tracks: dict[int, np.ndarray] = {}
        # Packed 2-bit band-level rows (position.py) keyed by arrangement_id: (T, 3) uint8
        self._level_rows: dict[int, np.ndarray] = {}

    def add_song(
        self,
        song_id: str,
        embeddings: np.ndarray,
        offsets_s: np.ndarray,
        stage2_track: MultiSignalTrack | None = None,
        level_rows: np.ndarray | None = None,
    ) -> int:
        """Append one arrangement's Stage-1 shingle embeddings (+ optional Stage-2 track) under `song_id`.

        Can be called multiple times for the same `song_id` (e.g. original + MR + acoustic).
        Returns the assigned integer arrangement_id.
        """
        idx = self._sid_to_idx.get(song_id)
        if idx is None:
            idx = len(self._song_ids)
            self._sid_to_idx[song_id] = idx
            self._song_ids.append(song_id)
        arr_id = self._next_arr_id
        self._next_arr_id += 1
        q = quantize_unit_int8(np.asarray(embeddings, dtype=np.float32))
        self._q_embs.append(q)
        self._row_sids.append(np.full(len(q), idx, dtype=np.int32))
        self._row_aids.append(np.full(len(q), arr_id, dtype=np.int32))
        self._row_offs.append(np.asarray(offsets_s, dtype=np.float32))
        if stage2_track is not None:
            self._s2_tracks[arr_id] = pack_multisignal_int8(stage2_track)
        if level_rows is not None:
            self._level_rows[arr_id] = level_rows
        return arr_id

    def get_stage2_track(self, arr_id: int) -> MultiSignalTrack | None:
        packed = self._s2_tracks.get(arr_id)
        return unpack_multisignal_int8(packed) if packed is not None else None

    def save(self, path: str | Path) -> int:
        """Save compact INT8 vector DB (+ Stage-2 tracks) as a single `.npz` file; returns size in bytes."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        q_all = np.concatenate(self._q_embs, axis=0) if self._q_embs else np.zeros((0, self.embed_dim), dtype=np.int8)
        s_all = np.concatenate(self._row_sids, axis=0) if self._row_sids else np.zeros((0,), dtype=np.int32)
        a_all = np.concatenate(self._row_aids, axis=0) if self._row_aids else np.zeros((0,), dtype=np.int32)
        o_all = np.concatenate(self._row_offs, axis=0) if self._row_offs else np.zeros((0,), dtype=np.float32)

        # Pack all Stage-2 tracks into a single contiguous int8 buffer + index table
        s2_aids = sorted(self._s2_tracks.keys())
        if s2_aids:
            s2_buf = np.concatenate([self._s2_tracks[aid] for aid in s2_aids], axis=0)
            s2_lens = np.array([len(self._s2_tracks[aid]) for aid in s2_aids], dtype=np.int32)
            s2_aid_arr = np.array(s2_aids, dtype=np.int32)
        else:
            s2_buf = np.zeros((0, 28), dtype=np.int8)
            s2_lens = np.zeros((0,), dtype=np.int32)
            s2_aid_arr = np.zeros((0,), dtype=np.int32)

        lv_aids = sorted(self._level_rows)
        levels = {
            "lv_buf": np.concatenate([self._level_rows[a] for a in lv_aids]),
            "lv_lens": np.array([len(self._level_rows[a]) for a in lv_aids], dtype=np.int32),
            "lv_aids": np.array(lv_aids, dtype=np.int32),
        } if lv_aids else {}

        np.savez(
            p,
            song_ids=np.array(self._song_ids, dtype=object),
            q_embs=q_all,
            row_sids=s_all,
            row_aids=a_all,
            row_offs=o_all,
            s2_buf=s2_buf,
            s2_lens=s2_lens,
            s2_aids=s2_aid_arr,
            **levels,
            **({"s1_map": np.array([self.s1_scale, self.s1_offset])} if (self.s1_scale, self.s1_offset) != (1.0, 0.0) else {}),
            **({"model_id": np.array(self.model_id)} if self.model_id else {}),
            **({"dsp_version": np.array(self.dsp_version)} if self.dsp_version else {}),
        )
        return p.stat().st_size

    @classmethod
    def load(cls, path: str | Path, expect_model_id: str | None = None) -> ExternalVectorDB:
        data = np.load(path, allow_pickle=True)
        stamped = str(data["model_id"]) if "model_id" in data else None
        if expect_model_id is not None and stamped != expect_model_id:
            raise ValueError(f"model id mismatch: DB {path} is stamped {stamped!r}, expected {expect_model_id!r}")
        song_ids = [str(s) for s in data["song_ids"].tolist()]
        q_embs = data["q_embs"]
        row_sids = data["row_sids"]
        row_aids = data["row_aids"] if "row_aids" in data else np.zeros_like(row_sids)
        row_offs = data["row_offs"]
        s1_scale, s1_offset = data["s1_map"].tolist() if "s1_map" in data else (1.0, 0.0)
        db = cls(embed_dim=int(q_embs.shape[1]) if q_embs.ndim == 2 else 128, model_id=stamped,
                 dsp_version=str(data["dsp_version"]) if "dsp_version" in data else None,
                 s1_scale=s1_scale, s1_offset=s1_offset)
        db._song_ids = song_ids
        db._sid_to_idx = {s: i for i, s in enumerate(song_ids)}
        db._next_arr_id = int(row_aids.max()) + 1 if len(row_aids) > 0 else 0
        if len(q_embs) > 0:
            db._q_embs = [q_embs]
            db._row_sids = [row_sids]
            db._row_aids = [row_aids]
            db._row_offs = [row_offs]
        if "s2_buf" in data and len(data["s2_aids"]) > 0:
            buf = data["s2_buf"]
            lens = data["s2_lens"]
            aids = data["s2_aids"]
            pos = 0
            for aid, ln in zip(aids.tolist(), lens.tolist()):
                db._s2_tracks[int(aid)] = buf[pos : pos + int(ln)]
                pos += int(ln)
        if "lv_buf" in data:
            cuts = np.cumsum(data["lv_lens"])[:-1]
            db._level_rows = dict(zip(data["lv_aids"].tolist(), np.split(data["lv_buf"], cuts)))
        return db

    def to_shingle_index(
        self,
        catalog: SongCatalog,
        allowed_song_ids: set[str] | None = None,
        cohort: np.ndarray | None = None,
        asnorm_top_k: int = 50,
    ) -> ShingleIndex:
        """Build a searchable ShingleIndex (optionally filtered to one streamer's songbook)."""
        q_all = np.concatenate(self._q_embs, axis=0)
        s_all = np.concatenate(self._row_sids, axis=0)
        a_all = np.concatenate(self._row_aids, axis=0)
        o_all = np.concatenate(self._row_offs, axis=0)

        if allowed_song_ids is not None:
            keep_idxs = {self._sid_to_idx[sid] for sid in allowed_song_ids if sid in self._sid_to_idx}
            mask = np.isin(s_all, list(keep_idxs))
            q_all, s_all, a_all, o_all = q_all[mask], s_all[mask], a_all[mask], o_all[mask]

        embs_f32 = dequantize_unit_int8(q_all)
        idx_to_canonical = {i: sid for i, sid in enumerate(self._song_ids)}
        return ShingleIndex(
            embeddings=embs_f32,
            song_ids=s_all,
            offsets_s=o_all,
            cohort=cohort,
            asnorm_top_k=asnorm_top_k,
            idx_to_canonical_id=idx_to_canonical,
            catalog=catalog,
            arrangement_ids=a_all,
            s1_scale=self.s1_scale,
            s1_offset=self.s1_offset,
        )
