"""Self-managed canonical Song ID table (`Work -> Arrangement -> Performance`).

External IDs (SongStudio, MusicBrainz Work MBID, VocaDB, TJ/KY karaoke numbers)
are stored strictly as aliases on our own canonical `song_id` (e.g. `lc_000001`).
Original studio tracks, MRs, key-shifted MRs, and live performances all share
the same canonical `song_id`.
"""

from __future__ import annotations

from dataclasses import asdict, dataclass, field
import json
from pathlib import Path
import re
import unicodedata
import uuid


def normalize_alias(text: str) -> str:
    """Normalize a title string for alias lookup (not used as display value)."""
    s = unicodedata.normalize("NFKC", text or "").strip().lower()
    # Strip common live/version suffixes in brackets/parens if present
    s = re.sub(r"\s*[\(\[\{（【].*?(live|cover|mr|inst|ver\.?|키업|키다운|원키|노래방).*?[\)\]\}）】]", "", s)
    s = re.sub(r"[\s\W_]+", "", s)
    return s


@dataclass
class SongWork:
    """Canonical song entry (`RealEntry`) returned by the detector."""

    song_id: str  # UUIDv4 string, e.g. "550e8400-e29b-41d4-a716-446655440000"
    canonical_title: str
    original_title: str | None = None
    artist: str | None = None
    aliases: list[str] = field(default_factory=list)
    external_ids: dict[str, str] = field(default_factory=dict)

    def to_dict(self) -> dict:
        return asdict(self)

    @classmethod
    def from_dict(cls, data: dict) -> SongWork:
        return cls(
            song_id=data["song_id"],
            canonical_title=data["canonical_title"],
            original_title=data.get("original_title"),
            artist=data.get("artist"),
            aliases=list(data.get("aliases", [])),
            external_ids=dict(data.get("external_ids", {})),
        )


@dataclass(frozen=True)
class Arrangement:
    """Tier 2: specific audio arrangement (original, official_mr, tj_mr, ky_mr, key_shift)."""

    arrangement_id: str
    song_id: str
    kind: str  # "original" | "official_mr" | "karaoke_mr" | "live_kirinuki"
    semitone_shift: int = 0
    source_url: str | None = None
    audio_path: str | None = None


@dataclass(frozen=True)
class Performance:
    """Tier 3: observed live broadcast singing segment linked to a canonical `song_id`."""

    performance_id: str
    song_id: str
    streamer: str
    source_url: str
    start_s: float | None = None
    end_s: float | None = None
    semitone_shift: int | None = None


class SongCatalog:
    """Self-managed canonical Song ID registry backed by a diff-friendly JSONL file."""

    def __init__(self, works: list[SongWork] | None = None) -> None:
        self._by_id: dict[str, SongWork] = {}
        self._alias_to_id: dict[str, str] = {}
        self._ext_to_id: dict[tuple[str, str], str] = {}
        for w in works or []:
            self._index_work(w)

    def _index_work(self, w: SongWork) -> None:
        self._by_id[w.song_id] = w
        for raw in [w.canonical_title, w.original_title, *w.aliases]:
            if raw:
                key = normalize_alias(raw)
                if key:
                    self._alias_to_id.setdefault(key, w.song_id)
        for src, ext_id in w.external_ids.items():
            if ext_id:
                self._ext_to_id[(src, str(ext_id))] = w.song_id

    def __len__(self) -> int:
        return len(self._by_id)

    def get(self, song_id: str) -> SongWork | None:
        return self._by_id.get(song_id)

    def all_works(self) -> list[SongWork]:
        return sorted(self._by_id.values(), key=lambda w: w.song_id)

    def resolve(
        self,
        title: str | None = None,
        external_source: str | None = None,
        external_id: str | None = None,
    ) -> SongWork | None:
        """Resolve an external ID or title alias to a canonical `SongWork`."""
        if external_source and external_id:
            sid = self._ext_to_id.get((external_source, str(external_id)))
            if sid:
                return self._by_id[sid]
        if title:
            key = normalize_alias(title)
            sid = self._alias_to_id.get(key)
            if sid:
                return self._by_id[sid]
        return None

    def register_or_merge(
        self,
        canonical_title: str,
        original_title: str | None = None,
        artist: str | None = None,
        aliases: list[str] | None = None,
        external_ids: dict[str, str] | None = None,
    ) -> SongWork:
        """Find existing canonical work by external_id or alias, or create a new `lc_XXXXXX` ID."""
        ext = external_ids or {}
        all_names = [n for n in [canonical_title, original_title, *(aliases or [])] if n]

        existing: SongWork | None = None
        for src, eid in ext.items():
            existing = self.resolve(external_source=src, external_id=eid)
            if existing is not None:
                break
        if existing is None:
            for name in all_names:
                existing = self.resolve(title=name)
                if existing is not None:
                    break

        if existing is not None:
            # Merge new aliases / metadata
            if not existing.original_title and original_title:
                existing.original_title = original_title
            if not existing.artist and artist:
                existing.artist = artist
            for name in all_names:
                if name != existing.canonical_title and name not in existing.aliases:
                    existing.aliases.append(name)
            for src, eid in ext.items():
                if eid and src not in existing.external_ids:
                    existing.external_ids[src] = str(eid)
            self._index_work(existing)
            return existing

        song_id = str(uuid.uuid4())
        dedup_aliases = []
        for name in aliases or []:
            if name and name != canonical_title and name not in dedup_aliases:
                dedup_aliases.append(name)
        work = SongWork(
            song_id=song_id,
            canonical_title=canonical_title,
            original_title=original_title,
            artist=artist,
            aliases=dedup_aliases,
            external_ids={k: str(v) for k, v in ext.items() if v},
        )
        self._index_work(work)
        return work

    def save(self, path: str | Path) -> None:
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for w in self.all_works():
                f.write(json.dumps(w.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path) -> SongCatalog:
        p = Path(path)
        if not p.exists():
            return cls()
        works = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    works.append(SongWork.from_dict(json.loads(line)))
        return cls(works)
