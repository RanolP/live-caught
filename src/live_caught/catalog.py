"""Self-managed canonical Song ID table (`Work -> Arrangement -> Performance`).

Record shape: docs/catalog-metadata.md. Original studio tracks, MRs, key-shifted MRs, and live performances all share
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


LANG_ORIGINAL = "original"


def _first_text(v) -> str | None:
    if isinstance(v, str):
        return v or None
    if isinstance(v, (list, tuple)) and v:
        return str(v[0]) or None
    return None


def guess_lang(text: str) -> str:
    """Rough script -> BCP 47 guess for a title string: Hangul `ko`, kana `ja`, other `en`; Han-only `ja`."""
    has_han = False
    for ch in text:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
            return "ko"
        if 0x3040 <= o <= 0x30FF:
            return "ja"
        if 0x4E00 <= o <= 0x9FFF:
            has_han = True
    return "ja" if has_han else "en"


@dataclass
class SongWork:
    """Canonical song record (`catalog/works.jsonl`).

    `title` = {"original": str | None, "<bcp47>": [titles...]} (first entry of a list = display title);
    `artists` = {artist_uuid: [roles]}; `sources` = {free label: url}.
    `artist_names` is runtime-only (resolved display names; filled by `SongCatalog`, embedded in the HTTP DB).
    """

    id: str  # UUID string; the only identity
    title: dict = field(default_factory=dict)
    artists: dict[str, list[str]] = field(default_factory=dict)
    sources: dict[str, str] = field(default_factory=dict)
    external_links: dict[str, str] = field(default_factory=dict)
    artist_names: list[str] = field(default_factory=list)

    # -- display helpers (web rule: title = first `ko`, else original; artist name `ko` else original)
    @property
    def song_id(self) -> str:
        return self.id

    @property
    def display_title(self) -> str:
        t = _first_text(self.title.get("ko")) or _first_text(self.title.get(LANG_ORIGINAL))
        if t:
            return t
        for k, v in self.title.items():
            t = _first_text(v)
            if t:
                return t
        return self.id[:8]

    @property
    def canonical_title(self) -> str:  # compat alias
        return self.display_title

    @property
    def display_artist(self) -> str | None:
        return ", ".join(self.artist_names) if self.artist_names else None

    @property
    def artist(self) -> str | None:  # compat alias
        return self.display_artist

    def all_titles(self) -> list[str]:
        out: list[str] = []
        for k, v in self.title.items():
            for t in ([v] if isinstance(v, str) else v or []):
                if t and t not in out:
                    out.append(t)
        return out

    def to_dict(self, embed: bool = False) -> dict:
        d = {
            "id": self.id,
            "title": self.title,
            "artists": self.artists,
            "sources": self.sources,
            "externalLinks": self.external_links,
        }
        if embed:  # self-contained blob for the HTTP DB (no artists table there)
            d["artist_names"] = self.artist_names
        return d

    @classmethod
    def from_dict(cls, data: dict) -> SongWork:
        if "song_id" in data and "id" not in data:  # legacy record (old releases / old HTTP DB blobs)
            title: dict = {}
            canon = data.get("canonical_title")
            orig = data.get("original_title")
            title["original"] = orig
            alts = [x for x in [canon, *data.get("aliases", [])] if x and x != orig]
            if alts:
                title["ko"] = alts
            return cls(
                id=data["song_id"],
                title=title,
                artist_names=[data["artist"]] if data.get("artist") else [],
            )
        return cls(
            id=data["id"],
            title=dict(data.get("title") or {}),
            artists={k: list(v) for k, v in (data.get("artists") or {}).items()},
            sources=dict(data.get("sources") or {}),
            external_links=dict(data.get("externalLinks") or {}),
            artist_names=list(data.get("artist_names") or []),
        )


@dataclass
class Artist:
    id: str
    name: dict = field(default_factory=dict)  # {"original": str, "<bcp47>": str}

    @property
    def display_name(self) -> str:
        return self.name.get("ko") or self.name.get(LANG_ORIGINAL) or self.id[:8]

    def to_dict(self) -> dict:
        return {"id": self.id, "name": self.name}

    @classmethod
    def from_dict(cls, data: dict) -> Artist:
        return cls(id=data["id"], name=dict(data.get("name") or {}))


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
    """Self-managed canonical Song ID registry backed by `catalog/works.jsonl` + `catalog/artists.jsonl`."""

    def __init__(self, works: list[SongWork] | None = None, artists: list[Artist] | None = None) -> None:
        self._by_id: dict[str, SongWork] = {}
        self._alias_to_id: dict[str, str] = {}
        self.artists: dict[str, Artist] = {a.id: a for a in artists or []}
        for w in works or []:
            self._index_work(w)

    def _index_work(self, w: SongWork) -> None:
        self._by_id[w.id] = w
        if w.artists and not w.artist_names:
            w.artist_names = [self.artists[a].display_name for a in w.artists if a in self.artists]
        for raw in w.all_titles():
            key = normalize_alias(raw)
            if key:
                self._alias_to_id.setdefault(key, w.id)

    def __len__(self) -> int:
        return len(self._by_id)

    def get(self, song_id: str) -> SongWork | None:
        return self._by_id.get(song_id)

    def title_of(self, song_id: str) -> str:
        w = self._by_id.get(song_id)
        return w.display_title if w else song_id[:8]

    def artist_of(self, song_id: str) -> str | None:
        w = self._by_id.get(song_id)
        return w.display_artist if w else None

    def all_works(self) -> list[SongWork]:
        return sorted(self._by_id.values(), key=lambda w: w.id)

    def resolve(self, title: str | None = None) -> SongWork | None:
        """Resolve a title string (any language) to a canonical `SongWork`."""
        if title:
            sid = self._alias_to_id.get(normalize_alias(title))
            if sid:
                return self._by_id[sid]
        return None

    def artist_by_name(self, name: str, create: bool = True) -> Artist | None:
        key = normalize_alias(name)
        for a in self.artists.values():
            if any(normalize_alias(v) == key for v in a.name.values() if isinstance(v, str)):
                return a
        if not create:
            return None
        a = Artist(id=str(uuid.uuid4()), name={LANG_ORIGINAL: name})
        self.artists[a.id] = a
        return a

    def register_or_merge(
        self,
        title: dict,
        artist: str | None = None,
        sources: dict[str, str] | None = None,
    ) -> SongWork:
        """Find an existing work by any title string, or create a new one with a fresh UUID."""
        names = [t for t in SongWork(id="", title=title).all_titles()]
        existing: SongWork | None = None
        for name in names:
            existing = self.resolve(title=name)
            if existing is not None:
                break
        art = self.artist_by_name(artist) if artist else None
        if existing is not None:
            for lang, v in title.items():
                if lang == LANG_ORIGINAL:
                    if v and not existing.title.get(LANG_ORIGINAL):
                        existing.title[LANG_ORIGINAL] = v
                    continue
                lst = existing.title.setdefault(lang, [])
                for t in v:
                    if t not in lst:
                        lst.append(t)
            if art is not None and art.id not in existing.artists:
                existing.artists[art.id] = []
                existing.artist_names.append(art.display_name)
            for k, u in (sources or {}).items():
                existing.sources.setdefault(k, u)
            self._index_work(existing)
            return existing

        work = SongWork(
            id=str(uuid.uuid4()),
            title={k: (list(v) if isinstance(v, list) else v) for k, v in title.items()},
            artists={art.id: []} if art else {},
            sources=dict(sources or {}),
        )
        if art:
            work.artist_names = [art.display_name]
        self._index_work(work)
        return work

    def save(self, path: str | Path) -> None:
        """Write works.jsonl at `path` and artists.jsonl beside it."""
        p = Path(path)
        p.parent.mkdir(parents=True, exist_ok=True)
        with open(p, "w", encoding="utf-8") as f:
            for w in self.all_works():
                f.write(json.dumps(w.to_dict(), ensure_ascii=False) + "\n")
        with open(p.with_name("artists.jsonl"), "w", encoding="utf-8") as f:
            for a in sorted(self.artists.values(), key=lambda a: a.id):
                f.write(json.dumps(a.to_dict(), ensure_ascii=False) + "\n")

    @classmethod
    def load(cls, path: str | Path, artists_path: str | Path | None = None) -> SongCatalog:
        """Load works.jsonl (new or legacy records) and `artists.jsonl` next to it, if present."""
        p = Path(path)
        if not p.exists():
            return cls()
        ap = Path(artists_path) if artists_path else p.with_name("artists.jsonl")
        artists: list[Artist] = []
        if ap.exists():
            with open(ap, "r", encoding="utf-8") as f:
                artists = [Artist.from_dict(json.loads(l)) for l in f if l.strip()]
        works = []
        with open(p, "r", encoding="utf-8") as f:
            for line in f:
                line = line.strip()
                if line:
                    works.append(SongWork.from_dict(json.loads(line)))
        return cls(works, artists)
