"""Recover source URLs for v0.5.0 songs that have vectors but whose work has no source URL.

  recover_source_urls.py missing            # recompute and print the missing set (count)
  recover_source_urls.py candidates         # YouTube search + download + audio match (see match_audio)
  recover_source_urls.py apply RESULTS      # write matched URLs into catalog/works.jsonl

Local audio = what scripts/build_v030_db.py embedded (originals/mr manifests + wild_eval opus).
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DB = ROOT / "artifacts/release/live_caught_music_db_v0.5.0.lcvdb.npz"
UNRECOVERED = ROOT / "catalog/unrecovered_urls.jsonl"  # optional: {"song_id", "reason"}


def load(p: Path) -> list[dict]:
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def merge_map() -> dict[str, str]:
    m = {r["from"]: r["to"] for r in load(ROOT / "catalog/merges.jsonl")}
    def res(i):
        seen = set()
        while i in m and i not in seen:
            seen.add(i); i = m[i]
        return i
    return {k: res(k) for k in m}


def local_files() -> dict[str, list[tuple[str, Path]]]:
    """work id (after merges) -> [(kind, path)], kind in original|mr."""
    mm = merge_map()
    out: dict[str, list[tuple[str, Path]]] = {}
    def add(uid, kind, p):
        uid = mm.get(uid, uid)
        if p.exists() and (kind, p) not in out.setdefault(uid, []):
            out[uid].append((kind, p))
    for sub, keys in [("originals", (("original_path", "original"),)),
                      ("mr", (("original_path", "original"), ("mr_path", "mr")))]:
        d = ROOT / "data/audio" / sub
        for pm in sorted(d.glob("*.jsonl")):
            for x in load(pm):
                for k, kind in keys:
                    if k in x:
                        add(x["song_id"], kind, ROOT / x[k])
    for sub, kind in (("orig", "original"), ("mr", "mr")):
        for f in sorted((ROOT / "data/audio/wild_eval" / sub).glob("*.opus")):
            add(f.stem, kind, f)
    return out


def missing_set() -> list[str]:
    import numpy as np
    mm = merge_map()
    ids = {mm.get(i, i) for i in np.load(DB, allow_pickle=True)["song_ids"].tolist()}
    works = {w["id"]: w for w in load(ROOT / "catalog/works.jsonl")}
    return sorted(i for i in ids if i in works and not works[i].get("sources"))


YTDLP = ["uvx", "--from", "yt-dlp[default]", "yt-dlp", "--js-runtimes", "node"]
SCRATCH = Path("/tmp/claude-1000/-home-ranolp-Projects-RanolP-live-caught/f417b719-de59-409d-b865-158bcf836137/scratchpad/url_recovery")
TJ, KY = "UCZUhx8ClCv6paFW7qi3qljg", "UCDqaUIUSJP5EVMEI178Zfag"
THRESH_RATIO, THRESH_VOTES = 0.15, 1000  # see docs in final report; chosen from observed gap


import re
COVER_RE = re.compile(r"cover|커버|歌ってみた|歌わせて|covered", re.I)


def probe_dur(p: Path) -> float:
    import subprocess
    return float(subprocess.run(["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0", str(p)],
                                capture_output=True, text=True, check=True).stdout.strip())


def queries(w: dict, artists: dict, kind: str) -> list[str]:
    t = w["title"]
    titles = []
    for v in [t.get("original")] + [x for k, l in t.items() if k != "original" for x in (l or [])[:1]]:
        if v and v not in titles:
            titles.append(v)
    names = [artists[a]["name"].get("original") for a in w["artists"] if a in artists]
    art = names[0] if names else ""
    qs = []
    for tt in titles[:2]:
        qs.append(f"{tt} {art}".strip() if kind == "original" else f"{tt} {art} 노래방 MR".strip())
    if kind == "mr":
        qs.append(f"{titles[0]} TJ 노래방")
    return qs


def search(q: str, n: int = 8) -> list[dict]:
    import subprocess
    p = subprocess.run(YTDLP + [f"ytsearch{n}:{q}", "--flat-playlist", "-j", "--no-warnings"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("search failed: " + p.stderr[-300:])
    out = []
    for l in p.stdout.splitlines():
        if l.strip():
            j = json.loads(l)
            out.append(dict(id=j["id"], title=j.get("title"), dur=j.get("duration"), ch=j.get("channel_id"), chname=j.get("channel") or j.get("uploader")))
    return out


SKIP_RE = re.compile(r"歌ってみた|弾いてみた|叩いてみた|cover|커버", re.I)


def search_nico(q: str, n: int = 8) -> list[dict]:
    import subprocess, urllib.parse
    p = subprocess.run(["curl", "-sS", "-G", "https://snapshot.search.nicovideo.jp/api/v2/snapshot/video/contents/search",
                        "--data-urlencode", f"q={q}", "--data-urlencode", "targets=title,tags",
                        "--data-urlencode", "fields=contentId,title,lengthSeconds,viewCounter", "--data-urlencode", "_sort=-viewCounter",
                        "--data-urlencode", f"_limit={n}", "--data-urlencode", "_context=live-caught"], capture_output=True, text=True)
    if p.returncode != 0:
        raise RuntimeError("nico search failed: " + p.stderr[-300:])
    return [dict(id=d["contentId"], title=d["title"], dur=d.get("lengthSeconds"), ch=None, chname="niconico")
            for d in json.loads(p.stdout).get("data", []) if not SKIP_RE.search(d["title"] or "")]


def download(vid: str) -> Path | None:
    import subprocess
    dst = SCRATCH / "dl" / f"{vid}.opus"
    if dst.exists():
        return dst
    p = subprocess.run(YTDLP + ["-x", "--audio-format", "opus", "--audio-quality", "64K", "--no-warnings", "--no-playlist",
                                "-o", str(SCRATCH / "dl" / "%(id)s.%(ext)s"), (f"https://www.nicovideo.jp/watch/{vid}" if vid[:2] in ("sm", "nm", "so") and vid[2:].isdigit() else f"https://www.youtube.com/watch?v={vid}")],
                       capture_output=True, text=True)
    if p.returncode != 0:
        sys.stderr.write(f"download failed {vid}: {p.stderr[-300:]}\n")
        if any(k in p.stderr for k in ("429", "Sign in to confirm", "rate")):
            raise SystemExit(f"RATE_LIMIT {vid}")
        return None
    return dst if dst.exists() else None


def run_candidates(limit: int | None, only: list[str], shard: tuple[int, int] = (0, 1), wide: bool = False, nico: bool = False) -> None:
    sys.path.insert(0, str(ROOT / "scripts"))
    import _audio_match as am
    works = {w["id"]: w for w in load(ROOT / "catalog/works.jsonl")}
    artists = {a["id"]: a for a in load(ROOT / "catalog/artists.jsonl")}
    owner = {u: w["id"] for w in works.values() for u in w.get("sources", {}).values()}
    lf = local_files()
    ap_ = SCRATCH / "aliases.jsonl"
    aliases: dict[str, list[str]] = {}
    for a_ in (load(ap_) if ap_.exists() else []):
        aliases.setdefault(a_["song_id"], []).append(a_["title"])
    log = SCRATCH / ("attempts_nico.jsonl" if nico else "attempts_wide.jsonl" if wide else "attempts.jsonl")
    done = {(r["song_id"], r["file"]) for r in load(log)} if log.exists() else set()
    res_path = SCRATCH / "results.jsonl"
    units = []
    for sid in missing_set():
        if only and not any(sid.startswith(o) for o in only):
            continue
        files = lf.get(sid, [])
        kinds = {k for k, _ in files}
        want = "original" if "original" in kinds else "mr"
        for k, f in files:
            if k == want:
                units.append((sid, k, f))
    units = [u for j, u in enumerate(units) if j % shard[1] == shard[0]]
    if limit:
        units = units[:limit]
    import time
    for sid, kind, f in units:
        rel = str(f.relative_to(ROOT))
        if (sid, rel) in done:
            continue
        w = works[sid]
        dur = probe_dur(f)
        tol = max(60.0, 0.40 * dur) if (wide or nico) else max(25.0, 0.15 * dur)
        cands, seen = [], set()
        qs = queries(w, artists, kind)
        if wide or nico:
            tl = [v for k, l in w["title"].items() for v in ([l] if isinstance(l, str) else (l or []))]
            nm = [artists[x]["name"].get("original") or "" for x in w["artists"] if x in artists]
            qs += [t for t in dict.fromkeys(tl)][:3] + [f"{t} {n}" for t in tl[:3] for n in nm[:1]] + [f"{t} 歌ってみた" for t in tl[:0]]
            for al in aliases.get(sid, []):
                qs += [al, f"{al} {nm[0]}" if nm else al]
            qs = list(dict.fromkeys(q.strip() for q in qs if q.strip()))
        for q in qs:
            for c in (search_nico(q, 8) if nico else search(q, 15 if wide else 8)):
                if c["id"] not in seen:
                    seen.add(c["id"]); cands.append(c)
        elig = [c for c in cands if c["dur"] and abs(c["dur"] - dur) <= tol]
        elig.sort(key=lambda c: abs(c["dur"] - dur))
        fl = am.fingerprint(f)
        tried = []
        matched = None
        for c in elig[: 6 if (wide or nico) else 3]:
            url = f"https://www.nicovideo.jp/watch/{c['id']}" if nico else f"https://www.youtube.com/watch?v={c['id']}"
            if url in owner and owner[url] != sid:
                tried.append(dict(id=c["id"], title=c["title"], note=f"owned_by {owner[url]}"))
                continue
            d = download(c["id"])
            if d is None:
                tried.append(dict(id=c["id"], title=c["title"], note="download_failed"))
                continue
            sc = am.score(fl, am.fingerprint(d))
            ok = sc["ratio"] >= THRESH_RATIO and sc["votes"] >= THRESH_VOTES
            if ok and kind == "mr" and COVER_RE.search(c["title"] or ""):
                tried.append(dict(id=c["id"], title=c["title"], note="rejected_cover_title_despite_match", match=False, **sc))
                continue
            tried.append(dict(id=c["id"], title=c["title"], dur=c["dur"], ch=c["ch"], **sc, match=ok))
            if ok:
                matched = dict(song_id=sid, file=rel, url=url, kind=kind, site="niconico" if nico else "youtube", channel=c["ch"], channel_name=c["chname"],
                               score=sc["ratio"], votes=sc["votes"], needs_review=sc["ratio"] < 0.40,
                               local_title=(w["title"].get("ko") or [w["title"].get("original")])[0], yt_title=c["title"], local_dur=dur, cand_dur=c["dur"])
                break
            time.sleep(1)
        with log.open("a") as fh:
            fh.write(json.dumps(dict(song_id=sid, file=rel, title=w["title"], kind=kind, local_dur=dur, queries=qs, n_search=len(cands),
                                     n_elig=len(elig), tried=tried, matched=bool(matched)), ensure_ascii=False) + "\n")
        if matched:
            with res_path.open("a") as fh:
                fh.write(json.dumps(matched, ensure_ascii=False) + "\n")
        print(sid[:8], w["title"].get("ko", ["?"])[0] if w["title"].get("ko") else w["title"].get("original"), "MATCH" if matched else "no",
              [(t["id"], round(t.get("ratio", -1), 3), t.get("votes")) for t in tried], flush=True)


def source_key(existing: dict, kind: str, channel: str | None) -> str:
    base = "original" if kind == "original" else "karaoke_tj" if channel == TJ else "karaoke_ky" if channel == KY else "karaoke"
    k, n = base, 1
    while k in existing:
        n += 1
        k = f"{base}_{n}"
    return k


def apply_results(path: Path) -> None:
    wp = ROOT / "catalog/works.jsonl"
    works = load(wp)
    byid = {w["id"]: w for w in works}
    owner = {u: w["id"] for w in works for u in w.get("sources", {}).values()}
    n = 0
    rows = load(path)
    for r in rows:
        w = byid[r["song_id"]]
        if r["url"] in owner:
            if owner[r["url"]] == w["id"]:
                r["source_key"] = next(k for k, u in w["sources"].items() if u == r["url"])
            continue
        key = source_key(w.setdefault("sources", {}), r["kind"], r.get("channel"))
        w["sources"][key] = r["url"]
        owner[r["url"]] = w["id"]
        r["source_key"] = key
        n += 1
    path.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in rows), encoding="utf-8")
    tmp = wp.with_suffix(".jsonl.tmp")  # atomic: other workers read works.jsonl concurrently
    tmp.write_text("".join(json.dumps(w, ensure_ascii=False) + "\n" for w in works), encoding="utf-8")
    tmp.replace(wp)
    print(f"applied {n} urls")


def try_ids(prefix: str, ids: list[str]) -> None:
    """Score explicit candidate ids (e.g. official links from namuwiki) against the song's local original file."""
    sys.path.insert(0, str(ROOT / "scripts"))
    import _audio_match as am
    sid = next(i for i in missing_set() if i.startswith(prefix))
    works = {w["id"]: w for w in load(ROOT / "catalog/works.jsonl")}
    owner = {u: w["id"] for w in works.values() for u in w.get("sources", {}).values()}
    kinds = local_files()[sid]
    want = "original" if any(k == "original" for k, _ in kinds) else "mr"
    for k, f in kinds:
        if k != want:
            continue
        fl = am.fingerprint(f)
        for vid in ids:
            nico = vid[:2] in ("sm", "nm", "so") and vid[2:].isdigit()
            url = f"https://www.nicovideo.jp/watch/{vid}" if nico else f"https://www.youtube.com/watch?v={vid}"
            if url in owner:
                print(sid[:8], vid, "owned_by", owner[url]); continue
            d = download(vid)
            if d is None:
                print(sid[:8], vid, "download_failed"); continue
            sc = am.score(fl, am.fingerprint(d))
            ok = sc["ratio"] >= THRESH_RATIO and sc["votes"] >= THRESH_VOTES
            print(sid[:8], vid, sc, "MATCH" if ok else "no", flush=True)
            if ok:
                t = works[sid]["title"]
                with (SCRATCH / "results.jsonl").open("a") as fh:
                    fh.write(json.dumps(dict(song_id=sid, file=str(f.relative_to(ROOT)), url=url, kind=want, site="niconico" if nico else "youtube",
                                             channel=None, channel_name="namuwiki official link", score=sc["ratio"], votes=sc["votes"],
                                             needs_review=sc["ratio"] < 0.40, local_title=(t.get("ko") or [t.get("original")])[0], yt_title="(namuwiki link)",
                                             local_dur=probe_dur(f), cand_dur=None), ensure_ascii=False) + "\n")
                break


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["missing", "candidates", "apply", "try"])
    ap.add_argument("ids", nargs="*")
    ap.add_argument("--results", type=Path)
    ap.add_argument("--limit", type=int)
    ap.add_argument("--shard", default="0/1")
    ap.add_argument("--wide", action="store_true")
    ap.add_argument("--nico", action="store_true")
    ap.add_argument("--only", nargs="*", default=[])
    a = ap.parse_args()
    if a.cmd == "try":
        try_ids(a.ids[0], a.ids[1:])
        return 0
    if a.cmd == "apply":
        apply_results(a.results)
        return 0
    if a.cmd == "candidates":
        run_candidates(a.limit, a.only, tuple(map(int, a.shard.split("/"))), a.wide, a.nico)
        return 0
    if a.cmd == "missing":
        miss = missing_set()
        lf = local_files()
        un = {r["song_id"]: r["reason"] for r in load(UNRECOVERED)} if UNRECOVERED.exists() else {}
        left = [i for i in miss if i not in un]
        print(f"missing={len(miss)} (listed unrecovered={len(miss)-len(left)}, unexplained={len(left)}) with_local_file={sum(i in lf for i in miss)}")
        return 0
    return 0


if __name__ == "__main__":
    sys.exit(main())
