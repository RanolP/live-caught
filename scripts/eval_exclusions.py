"""Freeze evaluation works and their source videos before training."""

from __future__ import annotations

from collections import defaultdict
from collections.abc import Iterable
from datetime import date
import json
from pathlib import Path
import re
from uuid import UUID

from live_caught.catalog import SongCatalog
from live_caught.dbbuild import source_key

ROOT = Path(__file__).resolve().parents[1]
EXCLUSIONS = ROOT / "eval/training_exclusions.json"
ACAPPELLA_TEST = ROOT / "eval/acappella_test.json"
# Regression checks from chzzk VOD 16880991 (docs/encoder-training-plan.md): サムライハート, 言って。
REPORTED = {"380d79de-ee56-4e91-92e3-caedcac6f6b2", "e3532518-1204-43a8-afeb-29e6a29567c5"}


def discover_eval_song_ids(cat: SongCatalog) -> set[str]:
    """Copy of scripts/train_db_only.py:discover_eval_song_ids (that module imports torch)."""
    ids: set[str] = set()
    starter = ROOT / "data/audio/starter_manifest.jsonl"
    if starter.exists():
        for l in starter.read_text(encoding="utf-8").splitlines():
            if l.strip():
                e = json.loads(l)
                if e.get("role") in ("reference", "cover_clip") and (w := cat.resolve(title=e.get("title", ""))):
                    ids.add(w.song_id)
    for sub in [ROOT / "data/audio/originals", ROOT / "data/audio/mr"]:
        if sub.exists():
            for p in sorted(sub.glob("*eval*.jsonl")):
                for l in p.read_text(encoding="utf-8").splitlines():
                    if l.strip() and (sid := json.loads(l).get("song_id")):
                        ids.add(sid)
    wt = ROOT / "data/multistreamer/wild_targets.json"
    if wt.exists():
        for row in json.loads(wt.read_text(encoding="utf-8")).get("targets", []):
            if len(row) > 3 and (w := cat.resolve(title=row[3])):
                ids.add(w.song_id)
    for sub in ("orig", "mr"):
        d = ROOT / "data/audio/wild_eval" / sub
        if d.exists():
            ids.update(f.stem for f in d.glob("*.opus"))
    ms = ROOT / "data/multistreamer"
    if ms.exists():
        ts = re.compile(r"^\s*((?:\d{1,2}:)?\d{1,2}:\d{2})\s+(.+?)\s*$")
        for mf in sorted(ms.glob("*_meta.json")):
            try:
                d = json.loads(mf.read_text(encoding="utf-8"))
            except Exception:
                continue
            for c in d.get("comments") or []:
                lines = [m.groups() for l in (c.get("text") or "").splitlines() if (m := ts.match(l))]
                if len(lines) >= 70:
                    for _, t in lines:
                        if w := cat.resolve(title=t):
                            ids.add(w.song_id)
    return ids


def label_ids(directory: Path) -> set[str]:
    ids = set()
    files = sorted(p for p in directory.glob("*.json") if p.name != "dev_candidates.json")
    if not files:
        raise FileNotFoundError(f"No evaluation labels in {directory}")
    for path in files:
        data = json.loads(path.read_text(encoding="utf-8"))
        for field in ("ranges", "setlist"):
            for row in data.get(field) or []:
                if label := row.get("label"):
                    try:
                        ids.add(str(UUID(label)))
                    except ValueError:
                        continue  # Unknown Song, Not Singing, etc.
    return ids


def catalog_closure(seed: set[str], cat: SongCatalog) -> tuple[set[str], set[str]]:
    """Traverse catalog links and shared sources together, including merged-away IDs."""
    neighbors = defaultdict(set)
    for name, left, right in (("merges", "from", "to"), ("relations", "from", "to"), ("dupe_candidates", "a", "b")):
        path = ROOT / "catalog" / f"{name}.jsonl"
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            row = json.loads(line)
            if name == "relations" and row["kind"] != "version_of":
                continue
            a, b = row[left], row[right]
            neighbors[a].add(b)
            neighbors[b].add(a)

    # Source keys are distinct from UUIDs, so a shared video connects all its works.
    keys = set()
    for work in cat.all_works():
        for url in work.sources.values():
            if key := source_key(url):
                keys.add(key)
                neighbors[work.id].add(key)
                neighbors[key].add(work.id)

    seen = set(seed)
    pending = list(seed)
    while pending:
        for other in neighbors[pending.pop()] - seen:
            seen.add(other)
            pending.append(other)
    return seen - keys, seen & keys


def frozen_exclusions() -> dict[str, list[str]]:
    """The VOD evaluation works plus the works of the real a cappella test set (scripts/verify_acappella.py)."""
    parts = [json.loads(p.read_text(encoding="utf-8")) for p in (EXCLUSIONS, ACAPPELLA_TEST) if p.exists()]
    return {k: sorted({x for p in parts for x in p[k]}) for k in ("work_ids", "source_keys")}


def assert_clean(work_ids: Iterable[str], video_ids: Iterable[str]) -> None:
    """Reject excluded work UUIDs, raw video IDs or yt:/nico: source keys."""
    frozen = frozen_exclusions()
    works = set(work_ids).intersection(frozen["work_ids"])
    videos = set(video_ids)
    sources = {key for key in frozen["source_keys"] if key in videos or key.split(":", 1)[1] in videos}
    if works or sources:
        raise AssertionError(f"Evaluation overlap: work_ids={sorted(works)}, source_keys={sorted(sources)}")


def main() -> None:
    cat = SongCatalog.load(ROOT / "catalog/works.jsonl")
    seeds = {
        "live_sing_range": label_ids(ROOT / "eval/live_sing_range"),
        "gt2": label_ids(ROOT / "artifacts/cycle2/gt2"),
        "gt3": label_ids(ROOT / "artifacts/cycle3/gt3"),
        "discover_eval_song_ids": discover_eval_song_ids(cat),
        "reported": REPORTED,
    }
    seed = set.union(*seeds.values())
    works, sources = catalog_closure(seed, cat)
    counts = {name: len(ids) for name, ids in seeds.items()}
    counts["union"] = len(seed)
    result = {
        "work_ids": sorted(works),
        "source_keys": sorted(sources),
        "seed_counts": counts,
        "generated": date.today().isoformat(),
    }
    EXCLUSIONS.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    shown = sum(w.id in works for w in cat.all_works())
    print(f"{EXCLUSIONS}: {len(works)} works ({shown}/{len(cat)} in catalog), {len(sources)} sources, seeds={counts}")


if __name__ == "__main__":
    main()
