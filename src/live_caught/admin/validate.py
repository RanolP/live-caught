import collections
import json
import re
import sys
from pathlib import Path

from ..dbbuild import source_key

ROLES = {"vocal", "composer", "lyricist", "arranger", "feat"}
# BCP 47 (practical subset): language[-script][-region][-variant...][-x-private]; "original" handled separately
BCP47 = re.compile(r"^[a-z]{2,3}(-[A-Za-z]{4})?(-([A-Za-z]{2}|[0-9]{3}))?(-([A-Za-z0-9]{5,8}|[0-9][A-Za-z0-9]{3}))*(-x(-[A-Za-z0-9]{1,8})+)?$")
UUID = re.compile(r"^[0-9a-f]{8}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{4}-[0-9a-f]{12}$")


def validate(works, artists) -> tuple[list[str], list[str]]:
    errors: list[str] = []
    warns: list[str] = []

    aids: set[str] = set()
    for ar in artists:
        i = ar.get("id")
        if not isinstance(i, str) or not UUID.match(i):
            errors.append(f"artist: bad id {i!r}")
        elif i in aids:
            errors.append(f"artist: duplicate id {i}")
        if isinstance(i, str):
            aids.add(i)
        name = ar.get("name")
        if not isinstance(name, dict) or not isinstance(name.get("original"), str):
            errors.append(f"artist {i}: name.original must be a string")
        else:
            for k, v in name.items():
                if k != "original" and (not BCP47.match(k) or not isinstance(v, str)):
                    errors.append(f"artist {i}: bad name key/value {k!r}")

    ids: set[str] = set()
    url_owner: dict[str, list[str]] = collections.defaultdict(list)
    role_other: collections.Counter = collections.Counter()
    null_orig = 0
    nsrc = 0
    for w in works:
        i = w.get("id")
        if not isinstance(i, str) or not UUID.match(i):
            errors.append(f"work: missing/bad id {i!r}")
            continue
        if i in ids:
            errors.append(f"work: duplicate id {i}")
        ids.add(i)
        if "external_ids" in w:
            errors.append(f"work {i}: legacy external_ids present")
        t = w.get("title")
        if not isinstance(t, dict) or "original" not in t:
            errors.append(f"work {i}: title must be an object with `original`")
            t = t if isinstance(t, dict) else {}
        for k, v in t.items():
            if k == "original":
                if v is not None and not isinstance(v, str):
                    errors.append(f"work {i}: title.original must be a string or null")
                continue
            if not BCP47.match(k):
                errors.append(f"work {i}: language key {k!r} is not BCP 47")
            if not isinstance(v, list) or not v or not all(isinstance(x, str) and x for x in v):
                errors.append(f"work {i}: title.{k} must be a non-empty list of strings")
        if t.get("original") is None:
            null_orig += 1
        artist_map = w.get("artists", {})
        if not isinstance(artist_map, dict):
            errors.append(f"work {i}: artists must be an object")
            artist_map = {}
        links = w.get("externalLinks", {})
        if not isinstance(links, dict) or not all(isinstance(v, str) for v in links.values()):
            errors.append(f"work {i}: externalLinks must be an object of strings")
        for aid, roles in artist_map.items():
            if aid not in aids:
                errors.append(f"work {i}: artist id {aid} not in artists.jsonl")
            if not isinstance(roles, list) or not all(isinstance(r, str) for r in roles):
                errors.append(f"work {i}: artist roles must be a list of strings")
                continue
            for r in roles:
                if r not in ROLES:
                    role_other[r] += 1
        srcs = w.get("sources") or {}
        if not isinstance(srcs, dict):
            errors.append(f"work {i}: sources must be an object")
            srcs = {}
        for k, u in srcs.items():
            nsrc += 1
            if not isinstance(u, str) or not u:
                errors.append(f"work {i}: source URL must be a non-empty string")
                continue
            url_owner[source_key(u) or u].append(i)  # youtu.be/X and watch?v=X are one video
        # duplicate keys cannot survive json parsing silently; detect via raw text below
    for u, owners in url_owner.items():
        if len(set(owners)) > 1:
            errors.append(f"url on several works: {u} -> {sorted(set(owners))}")
        elif len(owners) > 1:
            errors.append(f"url repeated within work {owners[0]}: {u}")
    errors.extend(getattr(works, "errors", []))
    errors.extend(getattr(artists, "errors", []))
    if null_orig:
        warns.append(f"{null_orig} works have null title.original")
    for r, c in role_other.items():
        warns.append(f"role outside minimal set: {r!r} x{c}")

    return errors, warns
