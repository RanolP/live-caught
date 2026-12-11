"""Fetch a SongStudio songbook, dedup it against catalog/works.jsonl, and propose new works.

Stages (each writes JSON under --out):
  fetch  : GET all songs of a SongStudio user id (+ optional performances) -> songbook.json
  match  : normalize + match to catalog -> match.json {matched, unsure, new}
  apply  : (after review) append new works / merge aliases / add sources to catalog/*.jsonl
Public API, sequential requests, generic UA, no personal identifiers.
"""
from __future__ import annotations

import argparse, difflib, json, re, time, unicodedata, uuid, urllib.request
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
from live_caught.catalog import SongCatalog, SongWork, guess_lang  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CAT = ROOT / "catalog"
API = "https://api.songstudio.live/api/v1"
UA = "Mozilla/5.0 (X11; Linux x86_64) research-fetch"


def get(path: str):
    with urllib.request.urlopen(urllib.request.Request(API + path, headers={"User-Agent": UA}), timeout=30) as r:
        return json.load(r)


def norm(s: str | None) -> str:
    s = unicodedata.normalize("NFKC", s or "").lower()
    s = re.sub(r"\([^)]*\)|\[[^]]*\]", "", s)  # drop "(미완성)" style suffixes
    return re.sub(r"[\W_]+", "", s)


def load_jsonl(p: Path):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def match(songs: list[dict], cat: SongCatalog):
    by_title: dict[str, list] = {}
    for w in cat.all_works():
        for t in w.all_titles():
            by_title.setdefault(norm(t), []).append(w)
    keys = list(by_title)
    out = {"matched": [], "unsure": [], "new": []}
    seen_new: dict[tuple, dict] = {}
    for s in songs:
        nt, na = norm(s["title"]), norm(s["artist"])
        cands = by_title.get(nt, [])
        hit = None
        for w in cands:
            names = [norm(n) for n in w.artist_names]
            if not names or not na or any(wa == na or wa in na or na in wa for wa in names):
                hit = w
                break
        if hit:
            out["matched"].append({"ss": s, "song_id": hit.id})
        elif cands:
            out["unsure"].append({"ss": s, "why": "title match, artist differs", "cands": [(w.id, w.display_title, w.display_artist) for w in cands]})
        else:
            close = [k for k in difflib.get_close_matches(nt, keys, n=3, cutoff=0.82) if len(nt) >= 4]
            if close:
                out["unsure"].append({"ss": s, "why": "fuzzy title", "cands": [(w.id, w.display_title, w.display_artist) for k in close for w in by_title[k]]})
            else:
                key = (nt, na)
                if key in seen_new:  # duplicate inside the songbook itself
                    continue
                seen_new[key] = s
                out["new"].append({"ss": s})
    return out


MERGE_UNSURE = {"눈의 꽃", "우산"}  # decided by coordinator: same work, SongStudio title/artist become aliases


def add_titles(w, texts) -> None:
    """File each title string under its guessed language (first entry stays the display title)."""
    t = w.title
    for x in texts:
        if not x or x in w.all_titles():
            continue
        t.setdefault(guess_lang(x), []).append(x)


def source_key(w, base: str) -> str:
    key, n = base, 1
    while key in w.sources:
        n += 1
        key = f"{base}_{n}"
    return key


def apply(out: Path, delta: Path | None):
    """Idempotent: merge matched songs (titles + songstudio_map), add new works, add sources, write delta JSONL.

    SongStudio ids live only in catalog/songstudio_map.jsonl (not in the work record). Source URLs go into the
    work's `sources` (keys `original`, `karaoke`, numbered when repeated); a URL may belong to one work only.
    """
    plan = json.loads((out / "plan.json").read_text(encoding="utf-8"))
    prop = json.loads((out / "proposed.json").read_text(encoding="utf-8"))
    wp, mp = CAT / "works.jsonl", CAT / "songstudio_map.jsonl"
    cat = SongCatalog.load(wp)
    ss_map = load_jsonl(mp) if mp.exists() else []
    ss_to_sid = {r["songstudio_id"]: r["song_id"] for r in ss_map}

    def stamp(w, s, extra=()):
        ss_to_sid.setdefault(s["id"], w.id)
        add_titles(w, [s["title"], *s.get("aliases", []), *extra])

    for m in plan["same"]:
        if m["ss"]["id"] not in ss_to_sid:
            stamp(cat.get(m["song_id"]), m["ss"])
    # coordinator-approved merges of the two unsure titles
    merge_to = {}
    for u in json.loads((out / "match.json").read_text(encoding="utf-8"))["unsure"]:
        if u["ss"]["title"] in MERGE_UNSURE:
            merge_to[u["ss"]["id"]] = u["cands"][0][0]
            stamp(cat.get(u["cands"][0][0]), u["ss"], extra=[u["ss"]["artist"]])
    urls = {u for w in cat.all_works() for u in w.sources.values()}
    recs = []
    for r in prop:
        s = r["ss"]
        if s["id"] in merge_to:
            sid = merge_to[s["id"]]
        elif s["id"] in ss_to_sid:
            sid = ss_to_sid[s["id"]]
        else:
            lang = guess_lang(s["title"])
            # Hangul title -> original unknown (review); otherwise the title is the original
            title = {"original": None, "ko": [s["title"]]} if lang == "ko" else {"original": s["title"]}
            art = cat.artist_by_name(s["artist"]) if s.get("artist") else None
            w = SongWork(id=str(uuid.uuid4()), title=title, artists={art.id: []} if art else {})
            cat._index_work(w)
            add_titles(w, [x for x in s.get("aliases", []) if x != s["title"]])
            sid = w.id
            ss_to_sid[s["id"]] = sid
        w = cat.get(sid)
        for kind, v in (("original", r["orig"]), ("karaoke_mr", r["mr"])):
            if not v:
                continue
            url = f"https://www.youtube.com/watch?v={v}"
            if url in urls:
                continue
            urls.add(url)
            w.sources[source_key(w, "original" if kind == "original" else "karaoke")] = url
            recs.append({"song_id": sid, "kind": kind, "url": url})
    cat.save(wp)
    mp.write_text("".join(json.dumps({"songstudio_id": k, "song_id": v}) + "\n" for k, v in ss_to_sid.items()), encoding="utf-8")
    if delta:
        delta.write_text("".join(json.dumps(r) + "\n" for r in recs), encoding="utf-8")
    print("works", len(cat), "songstudio_map", len(ss_to_sid), "delta", len(recs))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("stage", choices=["fetch", "match", "apply"])
    ap.add_argument("--user-id", type=int, default=1353)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--delta", type=Path, help="apply: write embed delta JSONL here")
    a = ap.parse_args()
    a.out.mkdir(parents=True, exist_ok=True)
    if a.stage == "fetch":
        d = get(f"/songbook/{a.user_id}/songs?page=1&limit=500")
        (a.out / "songbook.json").write_text(json.dumps(d, ensure_ascii=False), encoding="utf-8")
        print("songs", len(d["songs"]), "of", d["total"])
    elif a.stage == "apply":
        apply(a.out, a.delta)
    else:
        songs = json.loads((a.out / "songbook.json").read_text(encoding="utf-8"))["songs"]
        m = match(songs, SongCatalog.load(CAT / "works.jsonl"))
        (a.out / "match.json").write_text(json.dumps(m, ensure_ascii=False, indent=1), encoding="utf-8")
        print({k: len(v) for k, v in m.items()})


if __name__ == "__main__":
    main()
