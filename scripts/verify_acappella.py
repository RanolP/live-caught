"""Check each downloaded a cappella cover against its claimed song by melody (docs/encoder-training-plan.md).

features: one npz per audio file (24-bin melody chroma at 5 fps, band envelope at 10 fps, accompaniment measures).
verdict:  thresholds -> data/covers_acappella/verdicts.jsonl, and the work-disjoint real test set eval/acappella_test.json.
match:    Qmax alignment of every cover with its claimed Original and with NEG random other works. The rank among those
          is the evidence, so the encoder (blind on unaccompanied singing) is not used.
Usage: nice -n 19 taskset -c 12-23 uv run --with numba python scripts/verify_acappella.py features|match|verdict
"""
import hashlib
import json
import re
import subprocess
import sys
from collections import Counter
from concurrent.futures import ProcessPoolExecutor
from functools import lru_cache
from pathlib import Path

import numba as nb
import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from live_caught.dbbuild import opus_path, source_key

OUT = ROOT / "artifacts/acappella-verify"
COV = ROOT / "data/covers_acappella"
VOC = ROOT / "data/vocals_deformer"
SR, NFFT, HOP, WORKERS, NEG, STACK = 16000, 4096, 1600, 10, 100, 9
rows = lambda p: [json.loads(x) for x in open(p) if x.strip()]
F0 = 98.0 * 2 ** (np.arange(3 * 24 + 12) / 24)  # G2..C#6, quarter tones
NH = 10


def features(job):
    src, dst = job
    if dst.exists():
        return None
    p = subprocess.run(["ffmpeg", "-nostdin", "-v", "error", "-i", str(src), "-ac", "1", "-ar", str(SR), "-f", "f32le", "-"],
                       capture_output=True)
    x = np.frombuffer(p.stdout, np.float32)
    if len(x) < 10 * SR:
        return f"{src.name}: {p.stderr.decode()[-200:]}"
    n = 1 + (len(x) - NFFT) // HOP
    win, f = np.hanning(NFFT).astype(np.float32), np.fft.rfftfreq(NFFT, 1 / SR)
    P = np.empty((n, 1025), np.float32)  # up to 4 kHz
    for i in range(0, n, 512):
        idx = (np.arange(i, min(n, i + 512)) * HOP)[:, None] + np.arange(NFFT)
        P[i:i + 512] = np.abs(np.fft.rfft(x[idx] * win, axis=1)[:, :1025]) ** 2
    f = f[:1025]
    h = np.arange(1, NH + 1)
    grid = np.clip(np.rint(F0[:, None] * h / (SR / NFFT)).astype(int), 0, 1023)
    M = np.sqrt(P)
    pk = np.maximum(np.maximum(M[:, np.maximum(grid - 1, 0)], M[:, grid]), M[:, grid + 1]) * (F0[:, None] * h < 3900)
    sal = (np.sqrt(pk) * 0.8 ** (h - 1)).sum(-1)
    sal = np.maximum(sal - np.median(sal, 1, keepdims=True), 0) ** 2
    e = P[:, f >= 60].sum(1)
    # accompaniment measures, energy weighted over the louder frames
    loud = e > np.quantile(e, .9) * 0.01
    best = sal.argmax(1)
    comb = np.zeros((len(F0), 1025), bool)
    for i, f0 in enumerate(F0):
        k = np.rint(f / f0)
        comb[i] = (k >= 1) & (np.abs(f - k * f0) <= np.maximum(0.03 * k * f0, 8)) & (k * f0 * 0.03 < f0 * 0.25)
    band = (f >= 60) & (f <= 1200)
    tone = (P * comb[best] * band).sum(1) / np.maximum((P * band).sum(1), 1e-9)
    w = np.sqrt(e) * loud
    low = P[:, (f >= 30) & (f < 75)].sum(1)
    ch = np.zeros((n, 24), np.float32)
    np.add.at(ch.T, np.arange(len(F0)) % 24, sal.T)
    ch *= loud[:, None]
    ch = ch[: n // 2 * 2].reshape(-1, 2, 24).sum(1)
    ch /= np.linalg.norm(ch, axis=1, keepdims=True) + 1e-9
    edge = np.geomspace(100, 3900, 25)
    env = np.stack([np.log(P[:, (f >= a) & (f < b)].sum(1) + 1e-4) if ((f >= a) & (f < b)).any() else np.zeros(n)
                    for a, b in zip(edge, edge[1:])], 1)
    np.savez(dst, ch=ch.astype(np.float16), env=env.astype(np.float16), tone=np.average(tone, weights=w + 1e-12),
             low=low.sum() / P[:, f >= 30].sum(), silent=1 - loud.mean())


@nb.njit(cache=True, fastmath=True)
def qmax(R):
    n, m = R.shape
    a, b, c, best = np.zeros(m), np.zeros(m), np.zeros(m), 0.0  # rows i-2, i-1, i
    for i in range(2, n):
        for j in range(2, m):
            d = max(b[j - 1], a[j - 1], b[j - 2])
            if R[i, j]:
                v = d + 1
            else:
                v = max(0.0, b[j - 1] - (0.5 if R[i - 1, j - 1] else 0.7), a[j - 1] - (0.5 if R[i - 2, j - 1] else 0.7),
                        b[j - 2] - (0.5 if R[i - 1, j - 2] else 0.7))
            c[j] = v
            if v > best:
                best = v
        a, b, c = b, c, a
        c[:] = 0
    return best


def stack(ch):
    ch = ch.astype(np.float32)
    return np.concatenate([ch[i:len(ch) - STACK + 1 + i] for i in range(STACK)], 1)


def align(a, b, k=0.1):
    """Best Qmax over the two likeliest transpositions, over sqrt of the reference length."""
    ga, gb = a.sum(0), b.sum(0)
    oti = np.argsort([-(np.roll(ga, s) @ gb) for s in range(24)])[:2]
    B, best = stack(b), (0.0, 0)
    for s in oti:
        S = stack(np.roll(a, s, 1)) @ B.T
        tr = np.partition(S, int(S.shape[1] * (1 - k)), 1)[:, int(S.shape[1] * (1 - k))][:, None]
        tc = np.partition(S, int(S.shape[0] * (1 - k)), 0)[int(S.shape[0] * (1 - k))][None]
        best = max(best, (qmax((S > tr) & (S > tc) & (S > 0)) / np.sqrt(len(B)), int(s)))
    return best


@lru_cache(None)
def load(p):
    z = np.load(p)
    return {k: z[k].astype(np.float32) for k in ("ch", "env")}


def same_recording(cov, voc):
    """Peak normalised cross-correlation of the band envelopes: near 1 when the file is the Original's own vocal."""
    hp = lambda e: (lambda d: d / (np.linalg.norm(d) + 1e-9))(np.diff(np.clip(e, np.quantile(e, .3), None), axis=0))
    a, b = hp(cov), hp(voc)
    if len(a) < len(b):
        a, b = b, a
    n = len(a) + len(b)
    cc = np.fft.irfft(np.fft.rfft(a, n, 0) * np.conj(np.fft.rfft(b, n, 0)), n, 0).sum(1)
    en = np.convolve((a ** 2).sum(1), np.ones(len(b)))[len(b) - 1:len(a)]
    return float((cc[: len(en)] / np.sqrt(np.maximum(en, en.max() * .1))).max())


def match(r):
    refs = json.loads((OUT / "refs.json").read_text())
    c = load(OUT / f"cov/{r['video_id']}.npz")
    rng = np.random.default_rng(int.from_bytes(r["video_id"].encode()[:7], "big"))
    out = dict(video_id=r["video_id"], work_id=r["work_id"])
    for kind in ("voc", "orig"):
        ref = refs[kind]
        if r["work_id"] not in ref:
            continue
        neg = [w for w in ref if w != r["work_id"]]
        neg = [neg[i] for i in rng.choice(len(neg), NEG, replace=False)]
        q, s = align(c["ch"], load(OUT / f"{kind}/{ref[r['work_id']]}.npz")["ch"])
        ns = np.array([align(c["ch"], load(OUT / f"{kind}/{ref[w]}.npz")["ch"])[0] for w in neg])
        out |= {f"{kind}_q": round(q, 3), f"{kind}_shift": s, f"{kind}_z": round(float((q - ns.mean()) / (ns.std() + 1e-6)), 2),
                f"{kind}_above": int((ns >= q).sum())}
        # null: a wrong work scored the same way against the other negatives
        out[f"{kind}_null_z"] = round(float((ns[0] - ns[1:].mean()) / (ns[1:].std() + 1e-6)), 2)
        if kind == "voc":
            out["same"] = round(same_recording(c["env"], load(OUT / f"voc/{ref[r['work_id']]}.npz")["env"]), 3)
    z = np.load(OUT / f"cov/{r['video_id']}.npz")
    return out | {k: round(float(z[k]), 4) for k in ("tone", "low", "silent")}


# Names of the streamers in the evaluation VODs, as they appear in the titles and channels here.
STREAMER = re.compile(r"달콤레나|^나나\)|두간|하시로|키요라|샤오 ?메이|임나은|모로이|유람 ")
SYNTH = re.compile(r"AI ?Cover|AI ?커버|初音|ミク|miku|vocaloid|ボカロ|ずんだもん|音MAD|VOICEVOX|CeVIO|synth ?v|鏡音|巡音|重音|可不|人力|len kagamine|rin kagamine|NEUTRINO|UTAU", re.I)
INSTR = re.compile(r"색소폰|saxophone|サックス|오카리나|하모니카|대금|가야금|해금", re.I)
TEST_WORKS = 50
# Read by title and channel before the set was first used: a group, a choir, overdubs, or possibly a separated vocal.
NOT_SOLO = set("92DavnNahJM ZxQ-U-RwRrc iTMoHjwzye4 YJkqfDW76s8 NSnHzdWgBrg zUUswcqED4s QDhb2OTedFg zFEuR_Z85-s CcDBYqgsqis".split())


def verdicts(man):
    """4.5 passed 0 of 2,342 wrong-song trials (4.0: 2, 3.0: 24). Accompaniment cuts are provisional: DeFormer vocals
    have tone 0.67-0.79 (quartiles) and low < 0.0002, full Originals 0.38-0.49 and 0.08-0.25."""
    from eval_exclusions import assert_clean, catalog_closure
    from live_caught.catalog import SongCatalog
    m = {r["video_id"]: r for r in rows(OUT / "match.jsonl")}
    out = []
    for r in man:
        x, text = m[r["video_id"]], f"{r['title']} || {r['channel']}"
        hit = any(x.get(f"{k}_z", 0) >= 4.5 and x[f"{k}_above"] == 0 for k in ("voc", "orig"))
        why = ("eval_streamer" if STREAMER.search(text) else "instrument" if INSTR.search(text) else
               "no_reference" if "orig_z" not in x and "voc_z" not in x else None if hit else "song_not_confirmed")
        form = ("original_vocal" if x.get("same", 0) >= 0.4 else
                "solo" if x["tone"] >= 0.7 and x["low"] < 0.01 and r["video_id"] not in NOT_SOLO else "arranged")
        out.append(r | dict(keep=why is None, why=why, form=form, synth=bool(SYNTH.search(text)),
                            **{k: x.get(k) for k in ("voc_z", "orig_z", "same", "tone", "low")}))
    kept = [r for r in out if r["keep"]]
    clean = [r for r in kept if r["form"] == "solo" and not r["synth"] and r["same"] is not None and r["same"] < 0.25]
    works = sorted({r["work_id"] for r in clean}, key=lambda w: hashlib.sha256(w.encode()).hexdigest())[:TEST_WORKS]
    test = [r for r in clean if r["work_id"] in works]
    closed, sources = catalog_closure(set(works), SongCatalog.load(ROOT / "catalog/works.jsonl"))
    held = closed | set(works)
    singers = {r["channel"] for r in test}  # a singer heard in training would make the test easier
    for r in out:
        r["split"] = "test" if r in test else "drop" if not r["keep"] or r["work_id"] in held or r["channel"] in singers else "train"
    path = ROOT / "eval/acappella_test.json"
    if path.exists() and json.loads(path.read_text())["queries"] != [{k: r[k] for k in ("video_id", "work_id")} for r in test]:
        sys.exit(f"{path} is frozen and differs from this result; delete it by hand to redraw")
    path.write_text(json.dumps(dict(queries=[{k: r[k] for k in ("video_id", "work_id")} for r in test],
                                    work_ids=sorted(held), source_keys=sorted(sources)), indent=1) + "\n")
    train = [r for r in out if r["split"] == "train"]
    assert_clean([r["work_id"] for r in train], [r["video_id"] for r in train])
    (COV / "verdicts.jsonl").write_text("".join(json.dumps(r, ensure_ascii=False) + "\n" for r in out))
    n = lambda s: (len(s), len({r["work_id"] for r in s}))
    print("files, works kept", n(kept), "dropped", Counter(r["why"] for r in out if not r["keep"]))
    for sp in ("train", "test"):
        for f in ("solo", "arranged", "original_vocal"):
            print(sp, f, n([r for r in out if r["split"] == sp and r["form"] == f]))
    print("held-out works with links", len(held), "sources", len(sources))


def main():
    man = rows(COV / "manifest.jsonl")
    for d in ("cov", "voc", "orig"):
        (OUT / d).mkdir(parents=True, exist_ok=True)
    if sys.argv[1] == "verdict":
        return verdicts(man)
    if sys.argv[1] == "features":
        safe = lambda k: k.replace(":", "_")
        voc = {r["work_id"]: r["key"] for r in rows(VOC / "manifest.jsonl")}
        orig, need = {}, set(voc) | {r["work_id"] for r in man}
        for w in rows(ROOT / "artifacts/cycle2/db/works.jsonl"):
            for role, url in (w.get("sources") or {}).items():
                k = voc.get(w["id"]) or source_key(url)
                if w["id"] in need and not role.startswith("karaoke") and k and opus_path(k).exists():
                    orig[w["id"]] = k
                    break
        (OUT / "refs.json").write_text(json.dumps({"voc": {w: safe(k) for w, k in voc.items()}, "orig": {w: safe(k) for w, k in orig.items()}}))
        jobs = [(COV / f"audio/{r['video_id']}.opus", OUT / f"cov/{r['video_id']}.npz") for r in man]
        jobs += [(VOC / f"{safe(k)}.flac", OUT / f"voc/{safe(k)}.npz") for k in voc.values()]
        jobs += [(opus_path(k), OUT / f"orig/{safe(k)}.npz") for k in orig.values()]
        fn, sink = features, None
    else:
        done = {r["video_id"] for r in rows(OUT / "match.jsonl")} if (OUT / "match.jsonl").exists() else set()
        jobs, fn, sink = [r for r in man if r["video_id"] not in done], match, open(OUT / "match.jsonl", "a")
    if len(sys.argv) > 2:
        jobs = jobs[:: max(1, len(jobs) // int(sys.argv[2]))]
    print(len(jobs), "jobs", flush=True)
    with ProcessPoolExecutor(WORKERS) as ex:
        for i, o in enumerate(ex.map(fn, jobs), 1):
            if sink:
                sink.write(json.dumps(o) + "\n"); sink.flush()
            elif o:
                print("FAILED", o, flush=True)
            if i % 100 == 0:
                print(f"{i}/{len(jobs)}", flush=True)
    print("finished", flush=True)


if __name__ == "__main__":
    main()
