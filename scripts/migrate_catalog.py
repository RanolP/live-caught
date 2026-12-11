"""One-shot migration: legacy catalog (works.jsonl + sources.jsonl) -> record shape of docs/catalog-metadata.md.

Inputs (legacy):  catalog/works.jsonl, catalog/sources.jsonl   (copied to <work>/input/ first)
Outputs:          catalog/works.jsonl, catalog/artists.jsonl, catalog/songstudio_map.jsonl,
                  catalog/merges.jsonl; catalog/sources.jsonl is removed.
                  <work>/review.json  = human-review list (nothing here is confirmed).

Rerunnable: it always reads the legacy input copy in <work>/input/ when present.
YouTube channel lookups come from <work>/yt_meta.tsv (id, channel, channel_id, title; see --fetch).
Artist and work ids are deterministic (uuid5); work ids are the legacy song_ids.
"""
from __future__ import annotations

import argparse
import collections
import json
import re
import shutil
import subprocess
import time
import unicodedata
import uuid
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"
ART_NS = uuid.UUID("6f0f5c9e-6c1a-4f55-9f0e-2a3f1a4b9d10")

# user-identified duplicates: (survivor, dropped)
MERGES = [
    ("07465078-217b-4660-a2d4-e8c457e3e4a9", "a9827733-47c7-490d-a8c7-d2f54403ace4"),  # 白日 / 백일
    ("8d91d800-1efb-4b9e-9d12-823bc52d82ea", "bf1f279a-8850-474a-887b-36548184f9d5"),  # 晚餐歌 / 만찬가
]

TJ_CHANNELS = {"TJ Karaoke Official Youtube Channel"}
# Shared-URL owners judged by reading the YouTube video title against the work titles (all still listed in review).
MANUAL_OWNER = {
    "8-62aIc0nQ8": ("26eef315-0d90-4eb0-a558-2a479957fc34", "video title 蜜月アン・ドゥ・トロワ = 밀월 Un Deux Trois"),
    "LrVh8ken6D4": ("4217af93", "video title からくり卍ばーすと = 꼭두각시(계략)卍버스트"),
}
KY_CHANNELS = {"금영 노래방 공식 유튜브 채널"}


def jl(path: Path) -> list[dict]:
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


def dump(path: Path, rows: list[dict]) -> None:
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")


# ---- script classification -------------------------------------------------
def scripts_of(s: str) -> set[str]:
    out = set()
    for ch in s:
        o = ord(ch)
        if 0xAC00 <= o <= 0xD7A3 or 0x1100 <= o <= 0x11FF or 0x3130 <= o <= 0x318F:
            out.add("hangul")
        elif 0x3040 <= o <= 0x30FF or 0x31F0 <= o <= 0x31FF or 0xFF66 <= o <= 0xFF9F:
            out.add("kana")
        elif 0x4E00 <= o <= 0x9FFF or 0x3400 <= o <= 0x4DBF:
            out.add("han")
        elif ch.isalpha() and o < 0x250:
            out.add("latin")
    return out


def klass(s: str) -> str | None:
    sc = scripts_of(s)
    if "hangul" in sc:
        return "ko"
    if "kana" in sc:
        return "ja"
    if "han" in sc:
        return "han"
    if "latin" in sc:
        return "en"
    return None


PAREN = re.compile(r"^(.+?)\s*[\(（]([^()（）]+)[\)）]$")


def split_parts(t: str) -> list[str]:
    """'ゴーストルール(고스트 룰)' -> two titles when the two sides are different scripts (one Hangul)."""
    m = PAREN.match(t.strip())
    if m:
        a, b = m.group(1).strip(), m.group(2).strip()
        ka, kb = klass(a), klass(b)
        if ka and kb and (ka == "ko") != (kb == "ko"):
            return [a, b]
    return [t.strip()]


def build_title(w: dict, notes: list[str]) -> dict:
    canon = (w.get("canonical_title") or "").strip()
    strings = [canon] + [a.strip() for a in w.get("aliases") or []]
    if w.get("original_title"):
        strings.insert(0, w["original_title"].strip())
    original = (w.get("original_title") or "").strip() or None
    parts: list[str] = []
    for s in strings:
        if s:
            parts.extend(split_parts(s))
    if original is None and canon:
        cp = split_parts(canon)
        # canonical (or its non-Hangul half) that is kana/Han/Latin becomes original
        for p in cp:
            # klass None = no letters at all (e.g. "8282", "1925"): script-neutral, so it is the original
            if klass(p) in ("ja", "han", "en", None):
                original = p
                break
    title: dict = {"original": original}
    for p in parts:
        k = klass(p)
        if k is None:
            continue
        if p == original:
            continue
        if k == "en" and original and p.casefold() == original.casefold():
            continue
        if k == "han":
            k = "ja"  # Han-only, not the original: file under ja (script alone cannot tell ja/zh)
        lst = title.setdefault(k, [])
        if p not in lst:
            lst.append(p)
    return title


# ---- artists ---------------------------------------------------------------
def artist_key(name: str) -> str:
    s = unicodedata.normalize("NFKC", name).casefold()
    return re.sub(r"[\s.]+", "", s)


def artist_name_record(name: str) -> dict:
    rec = {"original": name}
    k = klass(name)
    if k == "ko":
        rec["ko"] = name
    elif k == "ja":
        rec["ja"] = name
    return rec


# ---- sources ---------------------------------------------------------------
def load_meta(path: Path) -> dict[str, tuple[str, str, str]]:
    meta = {}
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            p = line.split("\t")
            if len(p) >= 4 and p[0]:
                meta[p[0]] = (p[1], p[2], "\t".join(p[3:]))
    return meta


def vid(url: str) -> str:
    m = re.search(r"[?&]v=([\w-]{11})", url)
    return m.group(1) if m else url


def fetch(urls: list[str], out: Path) -> None:
    """Fill yt_meta.tsv for URLs not yet cached (sequential chunks, >=0.5 s between requests)."""
    have = set(load_meta(out))
    todo = [u for u in urls if vid(u) not in have]
    for i in range(0, len(todo), 40):
        chunk = todo[i : i + 40]
        lst = out.parent / "_chunk.txt"
        lst.write_text("\n".join(chunk) + "\n")
        r = subprocess.run(
            ["uvx", "--from", "yt-dlp[default]", "yt-dlp", "--js-runtimes", "node", "--skip-download", "--ignore-errors",
             "--sleep-requests", "0.6", "--print", "%(id)s\t%(channel)s\t%(channel_id)s\t%(title)s", "-a", str(lst)],
            capture_output=True, text=True)
        with out.open("a", encoding="utf-8") as f:
            f.write(r.stdout)
        time.sleep(0.5)


def norm_title(s: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s).casefold())


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--work", type=Path, required=True, help="scratch dir holding input/, yt_meta.tsv, dedup/; review.json is written here")
    ap.add_argument("--dedup", type=Path, required=True, help="dir with artists.jsonl and candidates_v2.jsonl")
    ap.add_argument("--fetch", action="store_true", help="fetch missing YouTube metadata first")
    a = ap.parse_args()
    inp = a.work / "input"
    inp.mkdir(parents=True, exist_ok=True)
    for n in ("works.jsonl", "sources.jsonl"):
        if not (inp / n).exists():
            shutil.copy(CAT / n, inp / n)
    works = jl(inp / "works.jsonl")
    sources = jl(inp / "sources.jsonl")
    meta_path = a.work / "yt_meta.tsv"
    if a.fetch:
        shared0 = collections.defaultdict(set)
        for s in sources:
            shared0[s["url"]].add(s["song_id"])
        fetch(sorted({s["url"] for s in sources if s["kind"] == "karaoke_mr" or len(shared0[s["url"]]) > 1}), meta_path)
    meta = load_meta(meta_path)
    review: dict[str, list] = {k: [] for k in
        ("null_original", "null_artist", "artist_groups", "karaoke_unclassified", "shared_urls", "song_dup_candidates")}

    by_id = {w["song_id"]: w for w in works}
    ss_map = [{"songstudio_id": w["external_ids"]["songstudio"], "song_id": w["song_id"]}
              for w in works if (w.get("external_ids") or {}).get("songstudio") is not None]

    # ---- artists
    names = collections.Counter(w["artist"].strip() for w in works if w.get("artist"))
    groups: dict[str, list[str]] = collections.defaultdict(list)
    for n in names:
        groups[artist_key(n)].append(n)
    artist_id_of: dict[str, str] = {}
    artists = []
    for k, ns in sorted(groups.items()):
        best = max(ns, key=lambda n: (names[n], n))
        aid = str(uuid.uuid5(ART_NS, k))
        artists.append({"id": aid, "name": artist_name_record(best)})
        for n in ns:
            artist_id_of[n] = aid

    # ---- titles / artists per work
    out: dict[str, dict] = {}
    order = [w["song_id"] for w in works]
    for w in works:
        notes: list[str] = []
        rec = {
            "id": w["song_id"],
            "title": build_title(w, notes),
            "artists": {artist_id_of[w["artist"].strip()]: []} if w.get("artist") else {},
            "sources": {},
            "externalLinks": {},
        }
        out[w["song_id"]] = rec

    # ---- sources: dedupe, classify
    seen_pair = set()
    rows = []
    for s in sources:
        k = (s["song_id"], s["url"])
        if k in seen_pair:
            continue
        seen_pair.add(k)
        rows.append(s)
    owners = collections.defaultdict(list)
    for s in rows:
        owners[s["url"]].append(s["song_id"])

    def disp(sid: str) -> str:
        t = out[sid]["title"]
        return (t.get("ko") or [t.get("original")] or [sid])[0] if (t.get("ko") or t.get("original")) else sid

    # shared URLs: propose owner by comparing video title with work titles
    removed: set[tuple[str, str]] = set()
    for url, sids in sorted(owners.items()):
        if len(sids) < 2:
            continue
        m = meta.get(vid(url))
        vt = m[2] if m else ""
        nv = norm_title(vt)
        def score(sid: str) -> float:
            t = out[sid]["title"]
            cands = [t.get("original")] + [x for l in t.values() if isinstance(l, list) for x in l]
            sc = 0.0
            for c in cands:
                if c:
                    nc = norm_title(c)
                    if nc and nc in nv:
                        sc = max(sc, len(nc) / max(len(nv), 1) + 1)
            an = by_id[sid].get("artist")
            if an and norm_title(an) in nv:
                sc += 0.5
            return sc
        ranked = sorted(sids, key=lambda s: (-score(s), s))
        proposed = ranked[0]
        confidence = "title_match" if score(ranked[0]) >= 1 and score(ranked[0]) > score(ranked[-1]) else "none (arbitrary pick, decide by hand)"
        if vid(url) in MANUAL_OWNER:
            pre, why = MANUAL_OWNER[vid(url)]
            proposed = next(x for x in sids if x.startswith(pre))
            confidence = f"manual: {why}"
        kinds = {sid: [r["kind"] for r in rows if r["url"] == url and r["song_id"] == sid] for sid in sids}
        for sid in sids:
            if sid != proposed:
                removed.add((sid, url))
        review["shared_urls"].append({
            "url": url, "video_title": vt, "channel": m[0] if m else None,
            "proposed_owner": proposed, "confidence": confidence,
            "owners": [{"song_id": sid, "title": disp(sid), "artist": by_id[sid].get("artist"),
                        "kinds": kinds[sid], "match_score": round(score(sid), 2), "removed": sid != proposed} for sid in sids],
            "evidence": "video title vs work titles (substring match); the URL stays on proposed_owner only",
        })

    tally = collections.Counter()
    for s in rows:
        sid, url, kind = s["song_id"], s["url"], s["kind"]
        if (sid, url) in removed:
            continue
        srcs = out[sid]["sources"]
        if kind == "original":
            base = "original"
        else:
            m = meta.get(vid(url))
            ch = m[0] if m else None
            if ch in TJ_CHANNELS:
                base = "karaoke_tj"
            elif ch in KY_CHANNELS:
                base = "karaoke_ky"
            else:
                base = "karaoke"
                review["karaoke_unclassified"].append({
                    "song_id": sid, "title": disp(sid), "url": url, "channel": ch,
                    "channel_id": m[1] if m else None, "video_title": m[2] if m else None,
                    "evidence": "channel is neither TJ nor KY official" if m else "yt-dlp returned no metadata (unavailable?)"})
        key, n = base, 1
        while key in srcs:
            n += 1
            key = f"{base}_{n}"
        srcs[key] = url
        tally[base] += 1

    # ---- merges
    merges = []
    for keep, drop in MERGES:
        k, d = out[keep], out.pop(drop)
        order.remove(drop)
        for lang, v in d["title"].items():
            if lang == "original":
                if k["title"].get("original") is None:
                    k["title"]["original"] = v
                elif v and v != k["title"]["original"]:
                    k["title"].setdefault("ja", [])
                    if v not in k["title"]["ja"]:
                        k["title"]["ja"].append(v)
                continue
            lst = k["title"].setdefault(lang, [])
            for t in v:
                if t not in lst:
                    lst.append(t)
        for aid, roles in d["artists"].items():
            k["artists"].setdefault(aid, [])
            k["artists"][aid] += [r for r in roles if r not in k["artists"][aid]]
        for key, url in d["sources"].items():
            if url in k["sources"].values():
                continue
            base = re.sub(r"_\d+$", "", key)
            nk, n = base, 1
            while nk in k["sources"]:
                n += 1
                nk = f"{base}_{n}"
            k["sources"][nk] = url
        for r in ss_map:
            if r["song_id"] == drop:
                r["song_id"] = keep
        merges.append({"from": drop, "to": keep})
    # merged work's title for display after merge (ko may now hold both)
    for sid in order:
        t = out[sid]["title"]
        if t.get("original") is None:
            t.pop("original")
            t = {"original": None, **t}
            out[sid]["title"] = t

    # ---- review lists
    for sid in order:
        w, rec = by_id[sid], out[sid]
        t = rec["title"]
        if t.get("original") is None:
            cands = [x for l in t.values() if isinstance(l, list) for x in l if klass(x) in ("ja", "han", "en")]
            review["null_original"].append({"song_id": sid, "title": disp(sid), "artist": w.get("artist"),
                                            "titles": {k: v for k, v in t.items() if k != "original"},
                                            "candidates_from_other_titles": cands,
                                            "evidence": "no original_title and canonical title is Hangul"})
        if not rec["artists"]:
            review["null_artist"].append({"song_id": sid, "title": disp(sid), "evidence": "legacy artist is null"})
        elif (w.get("artist") or "").strip() in ("-", "—"):
            review["null_artist"].append({"song_id": sid, "title": disp(sid), "evidence": "legacy artist is the placeholder '-' (kept as an artist record; probably should be none)"})
    for g in jl(a.dedup / "artists.jsonl"):
        review["artist_groups"].append({**g, "ids": {n: artist_id_of.get(n) for n in g["names"]}})
    seen_g = {tuple(sorted(g["names"])) for g in jl(a.dedup / "artists.jsonl")}
    merged_variants = [{"names": sorted(ns), "merged_to": artist_id_of[ns[0]], "type": "trivial_spelling_auto_merged"}
                       for ns in groups.values() if len(ns) > 1]
    review["artist_groups"] += merged_variants
    mp = {frozenset(x) for x in MERGES}
    for c in jl(a.dedup / "candidates_v2.jsonl"):
        if frozenset((c["song_id_a"], c["song_id_b"])) in mp:
            continue
        review["song_dup_candidates"].append(c)

    # group unclassified karaoke rows by channel: a human decides per channel
    grp: dict = collections.OrderedDict()
    for r in review["karaoke_unclassified"]:
        g = grp.setdefault(r["channel_id"] or "unknown", {"channel": r["channel"], "channel_id": r["channel_id"], "rows": []})
        g["rows"].append(r)
    review["karaoke_unclassified"] = [
        {"channel": g["channel"], "channel_id": g["channel_id"], "row_count": len(g["rows"]),
         "sample_titles": [x["video_title"] for x in g["rows"][:2]],
         "rows": [{"song_id": x["song_id"], "title": x["title"], "url": x["url"]} for x in g["rows"]],
         "evidence": "channel is neither TJ nor KY official" if g["channel"] else "yt-dlp returned no metadata"}
        for g in sorted(grp.values(), key=lambda g: -len(g["rows"]))]

    # ---- write
    dump(CAT / "works.jsonl", [out[s] for s in order])
    dump(CAT / "artists.jsonl", artists)
    dump(CAT / "songstudio_map.jsonl", ss_map)
    dump(CAT / "merges.jsonl", merges)
    (CAT / "sources.jsonl").unlink(missing_ok=True)
    (a.work / "review.json").write_text(json.dumps(review, ensure_ascii=False, indent=1), encoding="utf-8")
    print("works", len(order), "artists", len(artists), "songstudio_map", len(ss_map), "merges", len(merges))
    print("sources", dict(tally))
    print("review", {k: len(v) for k, v in review.items()})


if __name__ == "__main__":
    main()
