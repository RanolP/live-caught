# /// script
# requires-python = ">=3.10"
# dependencies = []
# ///
"""Collect YouTube covers of the release-DB songs (training data for cross-arrangement matching).

  uv run scripts/collect_covers.py search [--limit N]   # phase A: metadata search + filter, no audio
  uv run scripts/collect_covers.py download             # phase B: fetch the accepted audio as 64K opus
  uv run scripts/collect_covers.py stats                # counts
  uv run scripts/collect_covers.py rejudge              # re-derive kinds/verdicts of searched rows, no network
  uv run scripts/collect_covers.py --acappella search   # unaccompanied singing instead, under data/covers_acappella/

Output under data/covers/: candidates.jsonl, accepted.jsonl, audio/<video_id>.opus, manifest.jsonl.
Both phases resume: works already in candidates.jsonl and video_ids already in audio/ are skipped.
Eval songs (LiveSingRangeEval VOD labels and the train_db_only eval manifests) are never searched.
"""

from __future__ import annotations

import argparse
from concurrent.futures import ThreadPoolExecutor
import json
from pathlib import Path
import random
import re
import subprocess
import sys
import threading
import time
import unicodedata

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught.catalog import SongCatalog, normalize_alias  # noqa: E402

OUT = ROOT / "data" / "covers"
CAND, ACC, MAN = OUT / "candidates.jsonl", OUT / "accepted.jsonl", OUT / "manifest.jsonl"
FAILED = OUT / "failed.jsonl"
AUDIO = OUT / "audio"
A_VODS = ("3TCowdo4WN4", "8Xlc9NOKjMY")
WRAP = ["nice", "-n", "19", "taskset", "-c", "12-23"]
YTDLP = ["uvx", "--from", "yt-dlp[default]", "yt-dlp", "--js-runtimes", "node"]
WORKERS = 2
MIN_S = 60
ACAPPELLA_MODE = False

# ---------------------------------------------------------------------------
# Work selection
# ---------------------------------------------------------------------------


def work_ids(path: Path) -> set[str]:  # same as scripts/export_site_timelines.py:work_ids (used by release.py)
    return {json.loads(x)["id"] for x in path.read_text(encoding="utf-8").splitlines() if x.strip()}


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


def vod_label_ids(all_vods: bool = False) -> set[str]:
    """Work ids labelled in the LiveSingRangeEval VODs (A1/A2; every eval file when all_vods)."""
    d = ROOT / "eval/live_sing_range"
    files = sorted(d.glob("*.json")) if all_vods else [d / f"{v}.json" for v in A_VODS]
    ids: set[str] = set()
    for f in files:
        try:
            j = json.loads(f.read_text(encoding="utf-8"))
        except Exception:
            continue
        ids.update(r["label"] for r in j.get("ranges", []) if re.fullmatch(r"[0-9a-f-]{36}", r.get("label", "")))
    return ids


def legacy_label_ids() -> set[str]:
    """Labels of the older relabelled eval copies, which hold works no longer in eval/live_sing_range."""
    ids: set[str] = set()
    for f in sorted((ROOT / "artifacts/cycle2/gt2").glob("*.json")) + sorted((ROOT / "artifacts/cycle3/gt3").glob("*.json")):
        j = json.loads(f.read_text(encoding="utf-8"))
        ids.update(r["label"] for r in (j.get("ranges") or []) + (j.get("setlist") or [])
                   if re.fullmatch(r"[0-9a-f-]{36}", r.get("label", "")))
    return ids


def catalog_closure(seed: set[str]) -> set[str]:
    """Grow seed over merges, version_of relations and same-URL dupes: a Korean version or a dupe of an eval song is the same composition."""
    edges = []
    for name, a, b in (("merges", "from", "to"), ("relations", "from", "to"), ("dupe_candidates", "a", "b")):
        p = ROOT / "catalog" / f"{name}.jsonl"
        if p.exists():
            edges += [(r[a], r[b]) for r in map(json.loads, p.read_text(encoding="utf-8").splitlines()) if r]
    out, grew = set(seed), True
    while grew:
        grew = False
        for a, b in edges:
            if (a in out) != (b in out):
                out |= {a, b}
                grew = True
    return out


def load_works():
    cat = SongCatalog.load(ROOT / "catalog/works.jsonl", ROOT / "catalog/artists.jsonl")
    shown = work_ids(ROOT / "catalog/works.jsonl")
    ev_disc = discover_eval_song_ids(cat)
    ev_vod = vod_label_ids()
    ev_vod_all = vod_label_ids(all_vods=True)
    excluded = catalog_closure(ev_disc | ev_vod | ev_vod_all | legacy_label_ids()) & shown
    works = [w for w in cat.all_works() if w.song_id in shown and w.song_id not in excluded]
    info = dict(shown=len(shown), disc=len(ev_disc & shown), vod_a=len(ev_vod & shown),
                vod_all=len(ev_vod_all & shown), excluded=len(excluded), remain=len(works))
    return cat, works, excluded, info


def catalog_video_ids() -> set[str]:
    ids: set[str] = set()
    pat = re.compile(r"(?:v=|youtu\.be/|/shorts/|/embed/|/live/)([A-Za-z0-9_-]{11})")
    for l in (ROOT / "catalog/works.jsonl").read_text(encoding="utf-8").splitlines():
        if l.strip():
            for u in (json.loads(l).get("sources") or {}).values():
                ids.update(pat.findall(u if isinstance(u, str) else ""))
    return ids


# ---------------------------------------------------------------------------
# Queries and filters
# ---------------------------------------------------------------------------

HANGUL = re.compile(r"[가-힣]")
JA = re.compile(r"[぀-ヿ一-鿿]")


def titles_of(w) -> tuple[str, list[str]]:
    t = w.title or {}
    ko = [x for x in (t.get("ko") or []) if isinstance(x, str)]
    return t.get("original") or (ko[0] if ko else ""), ko  # 15 works have original: null and only a Korean title


def queries_for(w, artist_names: list[str]) -> list[str]:
    orig, ko = titles_of(w)
    q: list[str] = []
    if HANGUL.search(orig):
        q = [f"{orig} 커버", f"{orig} 불러보았다", f"{orig} piano cover"]
    elif JA.search(orig):
        q = [f"{orig} 歌ってみた", f"{orig} 弾き語り"]
        q.append(f"{ko[0]} 커버" if ko else f"{orig} piano cover")
    else:
        a = artist_names[0] if artist_names else ""
        q = [f"{orig} {a} cover".strip(), f"{orig} acoustic cover", f"{orig} piano cover"]
        if ko:
            q[2] = f"{ko[0]} 커버"
    return q[:3]


def acappella_queries(w, artist_names: list[str]) -> list[str]:
    orig, ko = titles_of(w)
    if HANGUL.search(orig):
        return [f"{orig} 무반주", f"{orig} 아카펠라", f"{orig} acapella"]
    if JA.search(orig):
        return [f"{orig} アカペラ", f"{orig} アカペラ 歌ってみた", f"{ko[0]} 무반주" if ko else f"{orig} acapella"]
    a = artist_names[0] if artist_names else ""
    return [f"{orig} {a} acapella".replace("  ", " "), f"{orig} a cappella cover",
            f"{ko[0]} 무반주" if ko else f"{orig} アカペラ"]


def judge_acappella(w, c: dict, src_ids: set[str]) -> tuple[bool, str]:
    t = unicodedata.normalize("NFKC", c["title"] or "").casefold()
    if c["video_id"] in src_ids:
        return False, "catalog_source"
    if not ACAPPELLA.search(t) and not VOCALS_ONLY.search(t):
        return False, "no_acappella_marker"
    if KARAOKE.search(NO_MR.sub(" ", t)):
        return False, "karaoke_marker"
    if MEDLEY.search(t):
        return False, "medley"
    dur = c["duration_s"]
    if dur is None or not MIN_S <= dur <= 480:
        return False, "duration"
    if not any(v in norm(c["title"]) for v in title_variants(w)):
        return False, "no_song_title"
    return True, "ok"


def norm(s: str) -> str:
    return re.sub(r"[\W_]+", "", unicodedata.normalize("NFKC", s or "").casefold())


def title_variants(w) -> list[str]:
    orig, ko = titles_of(w)
    out = []
    for t in [orig, *ko]:
        for v in (t, re.sub(r"\s*[\(\[（【].*?[\)\]）】]\s*", " ", t)):
            n = norm(v)
            if n and n not in out:
                out.append(n)
    return out


def tokre(words: list[str]) -> re.Pattern:
    return re.compile("|".join(words))


KARAOKE = re.compile(r"karaoke|カラオケ|off ?vocal|オフボーカル|instrumental(?! cover)|(?<![a-z0-9])(inst|mr|tj|ky)(?![a-z0-9])|노래방|(?<!무)반주|\bmr\b")
MEDLEY = re.compile(r"medley|メドレー|메들리|mashup|マッシュアップ|mash-up")
MARKERS = ["歌ってみた", "cover", "커버", "불러", "弾き語り", "piano", "acoustic", "アレンジ", "arrange", "band", "バンド"]
SELF_OK = re.compile(r"live|acoustic|self[- ]?cover|ライブ|セルフカバー|라이브")


SING = ("歌ってみた", "弾き語り", "불러", "노래")
SING_VOCAL = re.compile(r"vocal(?!oid)")  # "vocaloid" in a title names the song's genre, not singing
INSTR = re.compile(r"piano|ピアノ|피아노|guitar|기타커버|ギター|tutorial|(?<![a-z])tab(?![a-z])|楽譜|sheet music|악보|"
                   r"fingerstyle|instrumental cover|오르골|music box")
# --acappella: a title must claim unaccompanied singing. The claim is unchecked until the audio is measured.
ACAPPELLA = re.compile(r"무반주|아카펠라|a ?cap+ell?a|アカペラ|無伴奏")
VOCALS_ONLY = re.compile(r"vocals? only|isolated vocal|보컬만|목소리만|ボーカルのみ|mr ?제거|mr removed|studio acap")
NO_MR = re.compile(r"(no|노|without) ?mr|mr ?(없이|없는|제거|removed)")
SUNG_KINDS = ("utattemita", "vocal_cover_ko", "acoustic_band", "other")


def cover_kind(title: str) -> str:
    """utattemita / vocal_cover_ko / acoustic_band / other are sung; instrumental is a title marking an
    instrument-only cover without any singing marker."""
    t = unicodedata.normalize("NFKC", title).casefold()
    if "歌ってみた" in t:
        return "utattemita"
    if INSTR.search(t) and not (any(k in t for k in SING) or SING_VOCAL.search(t)):
        return "instrumental"
    if "커버" in t or "불러" in t:
        return "vocal_cover_ko"
    if any(k in t for k in ("弾き語り", "acoustic", "アレンジ", "arrange", "band", "バンド")):
        return "acoustic_band"
    return "other"


def judge(w, artist_names: list[str], c: dict, src_ids: set[str]) -> tuple[bool, str]:
    vid, title, ch, dur = c["video_id"], c["title"] or "", c["channel"] or "", c["duration_s"]
    if vid in src_ids:
        return False, "catalog_source"
    t = unicodedata.normalize("NFKC", title).casefold()
    if KARAOKE.search(t):
        return False, "karaoke_marker"
    if MEDLEY.search(t):
        return False, "medley"
    if dur is None:
        return False, "no_duration"
    if dur < 60:
        return False, "too_short"
    if dur > 480:
        return False, "too_long"
    nt = norm(title)
    if not any(v in nt for v in title_variants(w)):
        return False, "no_song_title"
    if not any(m in t for m in MARKERS):
        return False, "no_cover_marker"
    nch = norm(ch)
    if nch and not SELF_OK.search(t):
        for a in artist_names:
            na = norm(a)
            if len(na) >= 2 and (na in nch or (len(nch) >= 3 and nch in na)):
                return False, "original_artist_channel"
    return True, "ok"


def artists_of(cat: SongCatalog, w) -> list[str]:
    names = []
    for aid in w.artists:
        a = cat.artists.get(aid)
        if a:
            names += [v for v in a.name.values() if isinstance(v, str)]
    return names


def select(rows: list[dict], taken: set[str]) -> None:
    """Mark filter-passing rows (in search order) accept or cap_*/dup_other_work.

    Up to 4 sung covers (2 per kind, kinds taken round-robin), then instrumental: 1 after 4 sung, else up to 2.
    At most 1 per channel and 5 per work; a video accepted for another work is never reused."""
    by_kind: dict[str, list[dict]] = {}
    for r in rows:
        if r["verdict"] == "pass":
            by_kind.setdefault(r["cover_kind"], []).append(r)
    chans: set[str] = set()
    n_kind: dict[str, int] = {}

    def take(r: dict, kind_cap: int, total: int, n: int) -> int:
        k = r["cover_kind"]
        if r["video_id"] in taken:
            r["verdict"], r["reason"] = "reject", "dup_other_work"
        elif n >= total:
            r["verdict"], r["reason"] = "reject", "cap_per_work"
        elif n_kind.get(k, 0) >= kind_cap:
            r["verdict"], r["reason"] = "reject", "cap_kind"
        elif r["channel"] in chans:
            r["verdict"], r["reason"] = "reject", "cap_channel"
        else:
            r["verdict"], r["reason"] = "accept", "ok"
            n_kind[k] = n_kind.get(k, 0) + 1
            chans.add(r["channel"])
            taken.add(r["video_id"])
            return n + 1
        return n

    if ACAPPELLA_MODE:
        n = 0
        for r in by_kind.get("acappella", []) + by_kind.get("vocals_only", []):
            n = take(r, 5, 5, n)
        return
    sung = [by_kind.get(k, []) for k in SUNG_KINDS]
    order = []
    while any(sung):
        order += [q.pop(0) for q in sung if q]
    n = 0
    for r in order:
        n = take(r, 2, 4, n)
    for r in by_kind.get("instrumental", []):
        n = take(r, 1 if n >= 4 else 2, 5, n)


# ---------------------------------------------------------------------------
# yt-dlp plumbing
# ---------------------------------------------------------------------------

RATE = re.compile(r"Sign in to confirm(?! your age)|HTTP Error 429|Too Many Requests|confirm you.re not a bot", re.I)
_lock = threading.Lock()
_rate_streak = 0
_searches = 0


class RateLimited(Exception):
    pass


def note_rate(limited: bool) -> None:
    global _rate_streak
    with _lock:
        _rate_streak = _rate_streak + 1 if limited else 0
        if _rate_streak >= 3:
            raise RateLimited("3 consecutive bot-check/429 responses")


def wait_for_load() -> None:
    while float(open("/proc/loadavg").read().split()[0]) > 12:
        print("load > 12, pausing 60s", flush=True)
        time.sleep(60)


def yt_search(query: str) -> list[dict]:
    global _searches
    with _lock:
        _searches += 1
        check = _searches % 200 == 0
    if check:
        wait_for_load()
    cmd = WRAP + YTDLP + ["--flat-playlist", "--dump-json", "--no-warnings", "--sleep-requests", "1",
                          f"ytsearch15:{query}"]
    p = subprocess.run(cmd, capture_output=True, text=True, timeout=180)
    note_rate(bool(RATE.search(p.stderr)) and not p.stdout.strip())
    hits = []
    for l in p.stdout.splitlines():
        try:
            j = json.loads(l)
        except Exception:
            continue
        if not j.get("id"):
            continue
        hits.append(dict(video_id=j["id"], title=j.get("title"), channel=j.get("channel") or j.get("uploader"),
                         duration_s=j.get("duration"), query=query))
    time.sleep(1)
    return hits


def append(path: Path, rows: list[dict]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("a", encoding="utf-8") as f:
        for r in rows:
            f.write(json.dumps(r, ensure_ascii=False) + "\n")


def read(path: Path) -> list[dict]:
    if not path.exists():
        return []
    return [json.loads(l) for l in path.read_text(encoding="utf-8").splitlines() if l.strip()]


# ---------------------------------------------------------------------------
# Commands
# ---------------------------------------------------------------------------


def cmd_search(args) -> int:
    cat, works, excluded, info = load_works()
    print("works:", info, flush=True)
    if info["excluded"] == 0 or info["excluded"] > info["shown"] / 2:
        print("eval exclusion count looks wrong, stopping", file=sys.stderr)
        return 2
    done = {r["work_id"] for r in read(CAND)}
    todo = [w for w in works if w.song_id not in done]
    if args.limit:
        todo = todo[: args.limit]
    print(f"{len(done)} works already searched, {len(todo)} to do", flush=True)
    if not todo:
        return 0
    src_ids = catalog_video_ids()
    taken = {r["video_id"] for r in read(ACC)}
    write_lock = threading.Lock()
    known: dict[str, list[dict]] = {}
    if ACAPPELLA_MODE:  # hits of the cover search count too
        for r in read(ROOT / "data/covers/candidates.jsonl"):
            if r.get("video_id"):
                known.setdefault(r["work_id"], []).append(
                    {k: r.get(k) for k in ("video_id", "title", "channel", "duration_s", "query")})

    def one(w) -> None:
        names = artists_of(cat, w)
        seen: dict[str, dict] = {}
        if ACAPPELLA_MODE:
            seen = {h["video_id"]: h for h in known.get(w.song_id, [])}
        for q in (acappella_queries if ACAPPELLA_MODE else queries_for)(w, names):
            for h in yt_search(q):
                seen.setdefault(h["video_id"], h)
        rows = []
        for h in seen.values():
            if ACAPPELLA_MODE:
                ok, why = judge_acappella(w, h, src_ids)
                t = unicodedata.normalize("NFKC", h["title"] or "").casefold()
                kind = "acappella" if ACAPPELLA.search(t) and not VOCALS_ONLY.search(t) else "vocals_only"
            else:
                (ok, why), kind = judge(w, names, h, src_ids), cover_kind(h["title"] or "")
            rows.append(dict(work_id=w.song_id, **h, cover_kind=kind,
                             verdict="pass" if ok else "reject", reason=why))
        with write_lock:
            select(rows, taken)
            if not rows:
                rows = [dict(work_id=w.song_id, video_id=None, verdict="none", reason="no_hits")]
            append(CAND, rows)
            append(ACC, [r for r in rows if r["verdict"] == "accept"])

    try:
        with ThreadPoolExecutor(WORKERS) as ex:
            for f in [ex.submit(one, w) for w in todo]:
                f.result()
    except RateLimited as e:
        print("STOP:", e, file=sys.stderr)
        return 3
    return 0


def cmd_rejudge(args) -> int:
    """Re-derive kind, filter verdict and selection of every searched row with the current rules (no network)."""
    cat, works, _, _ = load_works()
    by_id = {w.song_id: w for w in cat.all_works()}
    src_ids = catalog_video_ids()
    grouped: dict[str, list[dict]] = {}
    for r in read(CAND):
        grouped.setdefault(r["work_id"], []).append(r)
    taken: set[str] = set()
    out = []
    for wid, rows in grouped.items():
        w = by_id[wid]
        names = artists_of(cat, w)
        for r in rows:
            if not r.get("video_id"):
                continue
            ok, why = judge(w, names, r, src_ids)
            r["cover_kind"] = cover_kind(r["title"] or "")
            r["verdict"], r["reason"] = ("pass", "ok") if ok else ("reject", why)
        select(rows, taken)
        out += rows
    CAND.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out), encoding="utf-8")
    ACC.write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out if r["verdict"] == "accept"),
                   encoding="utf-8")
    return cmd_stats(args)


def cmd_download(args) -> int:
    acc = read(ACC)
    AUDIO.mkdir(parents=True, exist_ok=True)
    have = {r["video_id"] for r in read(MAN)}
    bad = {r["video_id"] for r in read(FAILED)}
    todo, seen = [], set()
    for r in acc:
        v = r["video_id"]
        if v in seen or v in have or v in bad:
            continue
        seen.add(v)
        if (AUDIO / f"{v}.opus").exists() and (AUDIO / f"{v}.opus").stat().st_size > 100_000:
            append(MAN, [manifest_row(r, AUDIO / f"{v}.opus")])  # file landed but manifest write was lost
            continue
        todo.append(r)
    print(f"{len(todo)} to download", flush=True)
    lock = threading.Lock()
    done = [0]

    def one(r) -> None:
        v = r["video_id"]
        cmd = WRAP + YTDLP + ["--no-playlist", "--quiet", "--no-warnings", "--sleep-requests", "1",
                              "--sleep-interval", "1", "--max-sleep-interval", "3",
                              "--match-filter", f"duration >= {MIN_S} & duration <= 480",
                              "-f", "bestaudio[ext=webm]/bestaudio/best", "-x", "--audio-format", "opus",
                              "--audio-quality", "64K", "-o", str(AUDIO / "%(id)s.%(ext)s"),
                              f"https://www.youtube.com/watch?v={v}"]
        p = subprocess.run(cmd, capture_output=True, text=True, timeout=600)
        f = AUDIO / f"{v}.opus"
        limited = bool(RATE.search(p.stderr))
        note_rate(limited)
        with lock:
            if f.exists() and f.stat().st_size > 100_000:
                append(MAN, [manifest_row(r, f)])
            else:
                f.unlink(missing_ok=True)
                if not limited:
                    append(FAILED, [dict(video_id=v, work_id=r["work_id"], err=p.stderr.strip()[-300:])])
            done[0] += 1
            if done[0] % 50 == 0:
                print(f"{done[0]}/{len(todo)}", flush=True)
                wait_for_load()

    try:
        with ThreadPoolExecutor(WORKERS) as ex:
            for f in [ex.submit(one, r) for r in todo]:
                f.result()
    except RateLimited as e:
        print("STOP:", e, file=sys.stderr)
        return 3
    return 0


def manifest_row(r: dict, f: Path) -> dict:
    return {k: r.get(k) for k in ("work_id", "video_id", "title", "channel", "duration_s", "query", "cover_kind")}


def cmd_stats(args) -> int:
    from collections import Counter
    c, a = read(CAND), read(ACC)
    print("works searched", len({r["work_id"] for r in c}), "hits", sum(1 for r in c if r["video_id"]),
          "accepted", len(a), "works with accepted", len({r["work_id"] for r in a}))
    print("reasons", Counter(r["reason"] for r in c if r["verdict"] != "accept"))
    print("kinds", Counter(r["cover_kind"] for r in a))
    print("projected GB", round(sum(r["duration_s"] or 0 for r in a) * 8000 / 8 / 1e9, 2))
    return 0


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sp = ap.add_subparsers(dest="cmd", required=True)
    s = sp.add_parser("search")
    s.add_argument("--limit", type=int, default=0, help="search at most N not-yet-searched works")
    s.set_defaults(fn=cmd_search)
    sp.add_parser("download").set_defaults(fn=cmd_download)
    sp.add_parser("rejudge").set_defaults(fn=cmd_rejudge)
    sp.add_parser("stats").set_defaults(fn=cmd_stats)
    ap.add_argument("--acappella", action="store_true", help="collect unaccompanied singing into data/covers_acappella/")
    a = ap.parse_args()
    if a.acappella:
        if a.cmd == "rejudge":
            ap.error("rejudge applies to the cover search only")
        global ACAPPELLA_MODE, OUT, CAND, ACC, MAN, FAILED, AUDIO, WORKERS, MIN_S
        ACAPPELLA_MODE, WORKERS, MIN_S = True, 1, 20  # one worker: the cover download shares the YouTube rate limit
        OUT = ROOT / "data" / "covers_acappella"
        CAND, ACC, MAN = OUT / "candidates.jsonl", OUT / "accepted.jsonl", OUT / "manifest.jsonl"
        FAILED, AUDIO = OUT / "failed.jsonl", OUT / "audio"
    return a.fn(a)


if __name__ == "__main__":
    sys.exit(main())
