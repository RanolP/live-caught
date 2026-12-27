"""Build the CPU-side uint8 CQT inputs and aligned anchors used by Gate 1."""
from __future__ import annotations

import json
import os
import sys
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
from live_caught import dbbuild as B
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from eval_exclusions import assert_clean, frozen_exclusions

BANK = ROOT / "data/cqt_bank"
VOC = ROOT / "data/vocals_deformer"
ACAP = ROOT / "data/covers_acappella"
VERIFY = ROOT / "artifacts/acappella-verify"
CACHE = BANK / ".gate1_cache"
W, HOP = 200, 50


def feature(path: Path) -> dict[str, np.ndarray]:
    with np.load(path) as z:
        return {k: z[k].astype(np.float32) for k in ("ch", "env")}


def stack(ch: np.ndarray) -> np.ndarray:
    ch = ch.astype(np.float32)
    return np.concatenate([ch[i:len(ch) - 9 + 1 + i] for i in range(9)], axis=1)


def rows(path: Path):
    return [json.loads(line) for line in path.read_text().splitlines() if line.strip()]


def write_atomic(path: Path, payload: bytes) -> None:
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        f.write(payload)
        f.flush()
        os.fsync(f.fileno())
    os.replace(tmp, path)


def save_bank(name: str, entries: list[tuple[str, np.ndarray]]) -> dict[str, list[int]]:
    path = BANK / f"{name}.npy"
    if path.exists():
        raise FileExistsError(f"refusing to replace existing bank {path}")
    idx, total = {}, 0
    for key, c in entries:
        idx[key] = [total, c.shape[1]]
        total += c.shape[1]
    tmp = path.with_name(path.name + ".tmp.npy")
    mm = np.lib.format.open_memmap(tmp, mode="w+", dtype=np.uint8, shape=(total, entries[0][1].shape[0]))
    for key, c in entries:
        off, length = idx[key]
        mm[off:off + length] = c.T
    mm.flush()
    del mm
    os.replace(tmp, path)
    write_atomic(BANK / f"{name}.json", (json.dumps(idx, ensure_ascii=False) + "\n").encode())
    return idx


def cached_cqt(key: str, source: Path, loader) -> np.ndarray:
    CACHE.mkdir(parents=True, exist_ok=True)
    safe = key.replace(":", "_")
    p = CACHE / f"{safe}.npy"
    if p.exists():
        return np.load(p, mmap_mode="r")
    c = np.clip(np.rint(loader(source) * 15), 0, 255).astype(np.uint8)
    tmp = p.with_name(p.name + ".tmp.npy")
    np.save(tmp, c)
    os.replace(tmp, p)
    return c


def active(c: np.ndarray) -> list[bool]:
    power = np.expm1(c.astype(np.float32) / 15)
    e = power.mean(0)
    p90 = max(float(np.quantile(e, .9)), 1e-8)
    result = []
    for t in range(0, max(1, c.shape[1] - W + 1), HOP):
        win = e[t:t + W]
        result.append(bool(len(win) == W and np.mean(win >= p90 * .01) >= .5))
    return result


def envelope_lag(cov: np.ndarray, voc: np.ndarray) -> float:
    def hp(e):
        d = np.diff(np.clip(e, np.quantile(e, .3), None), axis=0)
        return d / (np.linalg.norm(d) + 1e-9)
    a, b = hp(cov), hp(voc)
    swapped = len(a) < len(b)
    if swapped: a, b = b, a
    n = len(a) + len(b)
    cc = np.fft.irfft(np.fft.rfft(a, n, axis=0) * np.conj(np.fft.rfft(b, n, axis=0)), n, axis=0).sum(1)
    energy = np.convolve((a ** 2).sum(1), np.ones(len(b)))[len(b)-1:len(a)]
    pos = int(np.argmax(cc[:len(energy)] / np.sqrt(np.maximum(energy, energy.max() * .1))))
    lag = pos / 10.0
    return -lag if swapped else lag


def qpath(cov: np.ndarray, ref: np.ndarray) -> list[tuple[int, int]]:
    a, b = feature(cov), feature(ref)
    ga, gb = a["ch"].sum(0), b["ch"].sum(0)
    shifts = np.argsort([-(np.roll(ga, s) @ gb) for s in range(24)])[:2]
    best, best_path = 0., []
    for shift in shifts:
        A, Bm = stack(np.roll(a["ch"], int(shift), axis=1)), stack(b["ch"])
        S = A @ Bm.T
        tr = np.partition(S, int(S.shape[1] * .9), axis=1)[:, int(S.shape[1] * .9), None]
        tc = np.partition(S, int(S.shape[0] * .9), axis=0)[int(S.shape[0] * .9), None, :]
        R = (S > tr) & (S > tc) & (S > 0)
        n, m = R.shape; D = np.zeros((n, m), np.float32); P = np.zeros((n, m), np.uint8)
        score, end = 0., (0, 0)
        for i in range(2, n):
            vals = np.stack((D[i-1,1:m-1], D[i-2,1:m-1], D[i-1,:m-2]))
            prev_hit = np.stack((R[i-1,1:m-1], R[i-2,1:m-1], R[i-1,:m-2]))
            adjusted = vals - np.where(prev_hit,.5,.7)
            hit = R[i,2:m]
            k = np.where(hit[None,:], vals.argmax(axis=0), adjusted.argmax(axis=0))
            d = np.where(hit, vals.max(axis=0)+1, np.maximum(0.,adjusted.max(axis=0)))
            D[i,2:m] = d; P[i,2:m] = k + 1
            jbest = int(np.argmax(D[i,2:])) + 2
            if D[i,jbest] > score: score, end = float(D[i,jbest]), (i,jbest)
        if score > best:
            best = score; i, j = end; path = []
            while i >= 2 and j >= 2 and D[i,j] > 0:
                if R[i,j]: path.append((i,j))
                k = int(P[i,j])
                if k == 1: i,j=i-1,j-1
                elif k == 2: i,j=i-2,j-1
                elif k == 3: i,j=i-1,j-2
                else: break
            best_path = path[::-1]
    return best_path


def build_deformer() -> None:
    excluded = set(frozen_exclusions()["work_ids"])
    manifest = [r for r in rows(VOC / "manifest.jsonl") if r["work_id"] not in excluded and r["vocal_share"] >= .10]
    assert_clean([r["work_id"] for r in manifest], [r["key"] for r in manifest])
    if not manifest: raise RuntimeError("no clean DeFormer clips remain")
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    entries, masks = [], {}
    for r in manifest:
        key = r["key"]
        source = VOC / (key.replace(":", "_") + ".flac")
        def load_voc(p):
            return fe.log_cqt(decode_audio_16k_mono(p, sample_rate=16_000), cmvn=False)
        c = cached_cqt("deformer_" + key, source, load_voc)
        entries.append((key, c)); masks[key] = active(c)
    idx = save_bank("voc_deformer", entries)
    write_atomic(BANK / "voc_deformer_masks.json", (json.dumps(masks) + "\n").encode())
    print("voc_deformer", len(idx), "files", sum(map(len, masks.values())), "active windows")


def build_acap() -> None:
    B._init_worker()
    verdicts = rows(ACAP / "verdicts.jsonl")
    match = {r["video_id"]: r for r in rows(VERIFY / "match.jsonl")}
    selected = [r for r in verdicts if r["split"] == "train" and not r["synth"] and
                (r["form"] in ("solo", "arranged") or (r["form"] == "original_vocal" and r.get("same", 0) >= .4 and match[r["video_id"]].get("voc_shift") == 0))]
    assert_clean([r["work_id"] for r in selected], [r["video_id"] for r in selected])
    refs = json.loads((VERIFY / "refs.json").read_text())
    db_idx = json.loads((BANK / "db.json").read_text())
    deformer_idx = json.loads((BANK / "voc_deformer.json").read_text())
    voc_rows = {r["key"].replace(":", "_"): r for r in rows(VOC / "manifest.jsonl")}
    # The melody paths are the slow part, so they run in a pool; the rest is bookkeeping.
    jobs = {}
    for r in selected:
        if r["form"] == "original_vocal": continue
        kind = "orig" if match[r["video_id"]].get("orig_z", -99) >= 4.5 else "voc"
        safe_ref = refs[kind].get(r["work_id"])
        if safe_ref and (VERIFY / kind / f"{safe_ref}.npz").exists():
            jobs[r["video_id"]] = (VERIFY / "cov" / f"{r['video_id']}.npz", VERIFY / kind / f"{safe_ref}.npz")
    with Pool(6) as pool: paths = dict(zip(jobs, pool.starmap(qpath, jobs.values(), chunksize=8)))
    entries, pairs, masks = [], [], {}
    for n, r in enumerate(selected, 1):
        key = "acap:" + r["video_id"]
        c = cached_cqt(key, ACAP / "audio" / f"{r['video_id']}.opus", B.cqt_from_opus)
        entries.append((key, c)); masks[key] = active(c)
        m = match[r["video_id"]]
        anchors = []; ref_bank = "db"; ref_key = None
        if r["form"] == "original_vocal":
            cov_feat = feature(VERIFY / "cov" / f"{r['video_id']}.npz")
            voc_safe = refs["voc"].get(r["work_id"])
            vr = voc_rows.get(voc_safe)
            if not vr or vr["key"] not in db_idx: continue
            ref_key = vr["key"]  # start_s is a position in this upload, not in another one of the same song
            voc_feat_path = VERIFY / "voc" / f"{voc_safe}.npz"
            if not voc_feat_path.exists(): continue
            lag_s = envelope_lag(cov_feat["env"], feature(voc_feat_path)["env"])
            start = int(round((vr["start_s"] - lag_s) * 25))  # cover time t is Original time start + t
            for t in range(0, max(1, c.shape[1]-W+1), HOP):
                if masks[key][t // HOP] and start+t >= 0 and start+t+W <= db_idx[ref_key][1]: anchors.append([t, start+t])
        else:
            ref_kind = "orig" if m.get("orig_z", -99) >= 4.5 else "voc"
            safe_ref = refs[ref_kind].get(r["work_id"])
            path = paths.get(r["video_id"])
            if not path: continue
            if ref_kind == "voc":
                ref_bank = "deformer"; ref_key = voc_rows.get(safe_ref, {}).get("key")
            else: ref_key = next((k for k in db_idx if k.replace(":", "_") == safe_ref), None)
            ref_len = (db_idx if ref_bank == "db" else deformer_idx).get(ref_key, (0, 0))[1]
            for i, j in path[::10]:
                tc, tr = i * 5, j * 5  # features run at 5 fps, the CQT banks at 25
                step = max(0, min(len(masks[key])-1, tc // HOP))
                nearby = [(x,y) for x,y in path if i <= x < i+40]
                if tc+W > c.shape[1] or tr+W > ref_len or not masks[key][step] or len(nearby) < 18: continue
                slope = (nearby[-1][1]-nearby[0][1])/max(1,nearby[-1][0]-nearby[0][0]) if len(nearby)>1 else 1
                if .75 <= slope <= 1.33: anchors.append([tc, tr])
        if len(anchors) >= 1 and ref_key: pairs.append(dict(key=key, ref_key=ref_key, ref_bank=ref_bank, work_id=r["work_id"], form=r["form"], anchors=anchors))
        if n % 50 == 0: print("a cappella processed", n, "/", len(selected), "anchored", len(pairs), flush=True)
    if not entries: raise RuntimeError("no a cappella training files remain")
    if (BANK / "acap_train.npy").exists():
        idx = json.loads((BANK / "acap_train.json").read_text())
        if set(idx) != {key for key,_ in entries}: raise RuntimeError("existing Gate 1 a cappella bank does not match the cached manifest")
    else:
        idx = save_bank("acap_train", entries)
    write_atomic(BANK / "acap_train_masks.json", (json.dumps(masks) + "\n").encode())
    write_atomic(BANK / "pairs_acap.json", (json.dumps(pairs, ensure_ascii=False) + "\n").encode())
    from collections import Counter
    counts = Counter(p["form"] for p in pairs)
    minimum = {"solo": 165, "arranged": 340, "original_vocal": 75}
    print("acap_train", len(idx), "files", len(pairs), "anchored works", len({p['work_id'] for p in pairs}), "by form", dict(counts))
    if any(counts[k] < v for k,v in minimum.items()): raise RuntimeError(f"a cappella anchor pool is below half expected: {dict(counts)}")


if __name__ == "__main__":
    BANK.mkdir(parents=True, exist_ok=True)
    if not (BANK / "voc_deformer.npy").exists(): build_deformer()
    else: print("reusing existing Gate 1 DeFormer bank")
    build_acap()
