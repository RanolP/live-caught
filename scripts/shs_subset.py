"""SHS100K subset for the song-count comparison: does Covers80 follow the number of training songs?

List: github.com/NovaFrost/SHS100K2 `meta/` (copied to data/shs100k/), TRAIN split only. The 2025 list of
SecondHandSongs has 1,704 training songs, too few for this. Songs whose title matches Covers80 or an evaluation
song are dropped. Songs are shuffled once, so the first N of songs.json are nested subsets.

  uv run --with rapidfuzz python scripts/shs_subset.py select
  uv run python scripts/shs_subset.py download     # two versions per song, in that order; resumable
  uv run --with numba python scripts/shs_subset.py prepare   # cqt/, feat/, pairs.jsonl of the files so far; resumable
  uv run --project benchmarks/same-db-baselines python scripts/shs_subset.py teacher   # CLEWS rows, GPU; resumable
  uv run python scripts/gate1_train.py --arm cover32 --vocals shs --songs 648 --distil .5 --steps 6000 --stop-at 6000 --tag S648
"""
import json
import random
import re
import subprocess
import sys
import threading
import unicodedata
from concurrent.futures import ThreadPoolExecutor, as_completed
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
DIR = ROOT / "data/shs100k"
SONGS, AUDIO, MAN, FAILED = DIR / "songs.json", DIR / "audio", DIR / "manifest.jsonl", DIR / "failed.jsonl"
COVERS80 = ROOT / "artifacts/benchmarks/covers80/audio/coversongs/covers32k"
PER_SONG, MAX_TRIES = 2, 6
rows = lambda p: [json.loads(x) for x in open(p) if x.strip()] if p.exists() else []


def norm(s):
    s = unicodedata.normalize("NFKC", s).casefold().replace("_", " ")
    s = re.sub(r"[\(\[].*?[\)\]]", " ", s)
    return " ".join(re.sub(r"[^\w\s]", " ", s.replace("'", "")).split())


def select():
    from collect_covers import titles_of
    from eval_exclusions import frozen_exclusions
    from live_caught.catalog import SongCatalog
    from rapidfuzz import fuzz, process

    ids = lambda s: [tuple(x.split()) for x in open(DIR / f"SHS100K-{s}") if x.strip()]
    meta = {(p[0], p[1]): p for p in (x.rstrip("\n").split("\t") for x in open(DIR / "list", encoding="utf-8"))}
    vid = lambda i: meta[i][4].split("v=")[-1][:11]
    frozen = frozen_exclusions()
    banned = {norm(p.name) for p in COVERS80.iterdir() if p.is_dir()}
    assert len(banned) == 80, len(banned)
    held = set(frozen["work_ids"])
    for w in SongCatalog.load(ROOT / "catalog/works.jsonl").all_works():
        if w.id in held:
            title, others = titles_of(w)
            banned |= {norm(t) for t in (title, *others) if t}
    # A one-word title of an evaluation song ("You") is contained in hundreds of others, so it has to match the whole title.
    covers80 = {norm(p.name) for p in COVERS80.iterdir() if p.is_dir()}
    loose = sorted(t for t in banned if len(t) >= 2 and (t in covers80 or " " in t))
    whole = sorted(t for t in banned if len(t) >= 2)
    match = lambda t: (process.extractOne(t, loose, scorer=fuzz.token_set_ratio, score_cutoff=85)
                       or process.extractOne(t, whole, scorer=fuzz.ratio, score_cutoff=85))
    other_splits = {vid(i) for s in ("VAL", "TEST") for i in ids(s)} | {k.split(":", 1)[1] for k in frozen["source_keys"]}
    songs = {}
    for i in ids("TRAIN"):
        songs.setdefault(i[0], []).append(i)
    out, dropped, taken = [], [], set()
    order = sorted(songs)
    random.Random(0).shuffle(order)
    for sid in order:
        titles = {norm(meta[i][2]) for i in songs[sid]} - {""}
        hit = next(((t, m[0]) for t in titles if (m := match(t))), None)
        if hit:
            dropped.append((sid, *hit))
            continue
        versions = [i for i in songs[sid] if meta[i][5] == "True" and vid(i) not in other_splits | taken]
        random.Random(int(sid)).shuffle(versions)
        seen, pick = set(), []
        for i in versions:  # one version per performer
            if norm(meta[i][3]) not in seen:
                seen.add(norm(meta[i][3]))
                pick.append(dict(video_id=vid(i), title=meta[i][2], artist=meta[i][3]))
        if len(pick) >= PER_SONG:
            taken |= {p["video_id"] for p in pick}
            out.append(dict(song=f"shs:{sid}", versions=pick))
    SONGS.write_text(json.dumps(out, ensure_ascii=False))
    (DIR / "dropped.json").write_text(json.dumps(dropped, ensure_ascii=False, indent=0))
    print(len(songs), "songs,", len(dropped), "dropped by title,", len(out), "kept")


def download():
    import collect_covers as C
    AUDIO.mkdir(parents=True, exist_ok=True)
    have, bad, lock, count = {}, {r["video_id"] for r in rows(FAILED)}, threading.Lock(), [0]
    for r in rows(MAN):
        have.setdefault(r["song"], []).append(r["video_id"])

    def one(s):
        got = list(have.get(s["song"], []))
        for v in s["versions"][:MAX_TRIES]:
            if len(got) >= PER_SONG:
                break
            y = v["video_id"]
            if y in got or y in bad:
                continue
            f = AUDIO / f"{y}.opus"
            err = ""
            if not (f.exists() and f.stat().st_size > 100_000):
                p = subprocess.run(C.WRAP + C.YTDLP + [
                    "--no-playlist", "--quiet", "--no-warnings", "--sleep-requests", "1", "--sleep-interval", "1",
                    "--max-sleep-interval", "3", "--match-filter", "duration >= 60 & duration <= 480",
                    "-f", "bestaudio[ext=webm]/bestaudio/best", "-x", "--audio-format", "opus", "--audio-quality", "64K",
                    "-o", str(AUDIO / "%(id)s.%(ext)s"), f"https://www.youtube.com/watch?v={y}"],
                    capture_output=True, text=True, timeout=600)
                err = p.stderr
                limited = bool(C.RATE.search(err))
                C.note_rate(limited)
                if limited:
                    return
            with lock:
                if f.exists() and f.stat().st_size > 100_000:
                    got.append(y)
                    C.append(MAN, [dict(song=s["song"], **v)])
                else:
                    f.unlink(missing_ok=True)
                    C.append(FAILED, [dict(song=s["song"], video_id=y, err=err.strip()[-200:])])

    todo = [s for s in json.loads(SONGS.read_text()) if len(have.get(s["song"], [])) < PER_SONG]
    print(len(todo), "songs to fetch", flush=True)
    ex = ThreadPoolExecutor(C.WORKERS)
    try:
        for f in as_completed([ex.submit(one, s) for s in todo]):
            f.result()
            count[0] += 1
            if count[0] % 50 == 0:
                print(count[0], "/", len(todo), "songs,", len(rows(MAN)), "files,", len(rows(FAILED)), "failed", flush=True)
                C.wait_for_load()
    except C.RateLimited as e:
        ex.shutdown(cancel_futures=True)
        sys.exit(f"STOP: {e}")


def prepare_one(vid):
    """uint8 CQT (frames, 144) and the melody chroma that aligns two versions."""
    import numpy as np
    import torch
    from live_caught.dataset import decode_audio_16k_mono
    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    from verify_acappella import features
    src, dst = AUDIO / f"{vid}.opus", DIR / f"cqt/{vid}.npy"
    err = features((src, DIR / f"feat/{vid}.npz"))
    if err or dst.exists():
        return err
    torch.set_num_threads(1)
    c = LogFreqFrontend(LogFreqConfig(bins_per_octave=24)).log_cqt(decode_audio_16k_mono(src), cmvn=False)
    tmp = dst.with_suffix(".tmp.npy")
    np.save(tmp, np.clip(np.rint(np.asarray(c) * 15), 0, 255).astype(np.uint8).T)
    tmp.rename(dst)


def align_one(job):
    """Window starts (25 fps) of the same passage in both versions, with the acceptance rule of cover_bank.pairs."""
    import numpy as np
    from gate1_bank import HOP, W, active, qpath
    song, a, b = job
    ca, cb = (np.load(DIR / f"cqt/{v}.npy", mmap_mode="r") for v in (a, b))
    path, mask, anchors = qpath(DIR / f"feat/{a}.npz", DIR / f"feat/{b}.npz"), active(np.asarray(ca).T), []
    for i, j in path[::10]:
        ta, tb = i * 5, j * 5
        near = [(x, y) for x, y in path if i <= x < i + 40]
        if ta + W > len(ca) or tb + W > len(cb) or not mask[min(len(mask) - 1, ta // HOP)] or len(near) < 18:
            continue
        if .75 <= (near[-1][1] - near[0][1]) / max(1, near[-1][0] - near[0][0]) <= 1.33:
            anchors.append([ta, tb])
    return dict(song=song, a=a, b=b, anchors=anchors)


def prepare():
    from concurrent.futures import ProcessPoolExecutor
    for d in ("cqt", "feat"):
        (DIR / d).mkdir(exist_ok=True)
    ready = lambda v: (DIR / f"cqt/{v}.npy").exists() and (DIR / f"feat/{v}.npz").exists()
    man, pairs = rows(MAN), DIR / "pairs.jsonl"
    songs, done = {}, {r["song"] for r in rows(pairs)}
    for r in man:
        songs.setdefault(r["song"], []).append(r["video_id"])
    with ProcessPoolExecutor(6) as ex, open(pairs, "a") as sink:
        for e in ex.map(prepare_one, [r["video_id"] for r in man if not ready(r["video_id"])]):
            if e:
                print("FAILED", e, flush=True)
        jobs = [(s, *v[:2]) for s, v in songs.items() if s not in done and len(v) >= 2 and all(map(ready, v[:2]))]
        print(len(jobs), "songs to align", flush=True)
        for n, r in enumerate(ex.map(align_one, jobs), 1):
            sink.write(json.dumps(r) + "\n"); sink.flush()
            if n % 200 == 0:
                print(n, "/", len(jobs), flush=True)
    done = rows(pairs)
    print("done", len(done), "songs aligned,", sum(bool(r["anchors"]) for r in done), "with anchors", flush=True)


def teacher():
    from cover_bank import teacher as embed
    embed([v for r in rows(DIR / "pairs.jsonl") if r["anchors"] for v in (r["a"], r["b"])], AUDIO, DIR / "teacher")


if __name__ == "__main__":
    {"select": select, "download": download, "prepare": prepare, "teacher": teacher}[sys.argv[1]]()
