"""Training inputs for the cover encoder: CQT bank, dev split and CLEWS teacher embeddings of the verified covers.

bank     data/cqt_bank/covers.{npy,json} (uint8 CQT, as the other banks) and data/cqt_bank/covers_split.json
teacher  artifacts/cover-teacher/<video_id>.npy, float16 (n, 1024): row k is the 20 s window centred on our 8 s window
         at 2k s, the convention of artifacts/benchmarks/same-db-baselines/shared/db_rows.npy (the DB songs). Resumable.
  nice -n 19 taskset -c 12-23 uv run python scripts/cover_bank.py bank
  nice -n 19 taskset -c 12-23 uv run python scripts/cover_bank.py pairs     # data/cqt_bank/pairs_covers.json
  nice -n 19 taskset -c 12-23 uv run --project benchmarks/same-db-baselines python scripts/cover_bank.py teacher
"""
import json
import sys
from concurrent.futures import ThreadPoolExecutor
from multiprocessing import Pool
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
BANK, COV, OUT = ROOT / "data/cqt_bank", ROOT / "data/covers", ROOT / "artifacts/cover-teacher"
SPLIT = BANK / "covers_split.json"
DEV_WORKS = 100
PIANO = "729d0158-3190-4969-abad-a614c1013a8b"  # 変わらないもの: the user's reported miss
rows = lambda p: [json.loads(x) for x in open(p) if x.strip()]


def split():
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from eval_exclusions import assert_clean, catalog_closure, frozen_exclusions
    from live_caught.catalog import SongCatalog
    from verify_acappella import STREAMER

    man = {r["video_id"]: r for r in rows(COV / "manifest.jsonl")}
    ok = [r for r in rows(ROOT / "artifacts/covers-verify/match.jsonl")
          if any(r.get(f"{k}_z", 0) >= 4.5 and r[f"{k}_above"] == 0 for k in ("voc", "orig"))]
    keep = [r for r in ok if not STREAMER.search(f"{man[r['video_id']]['title']} || {man[r['video_id']]['channel']}")]
    # dev = the first works of the CLEWS probe, so its per-file scores stay comparable
    probe = [w for c, w, v, p in json.loads((ROOT / "artifacts/cover-probe/q.json").read_text())["rows"] if c == "cover"]
    dev, _ = catalog_closure({PIANO, *probe[:DEV_WORKS]}, SongCatalog.load(ROOT / "catalog/works.jsonl"))
    dev |= {PIANO, *probe[:DEV_WORKS]}
    out = [dict(video_id=r["video_id"], work_id=r["work_id"], kind=man[r["video_id"]]["cover_kind"],
                split="dev" if r["work_id"] in dev else "train") for r in keep]
    assert_clean([r["work_id"] for r in out], [r["video_id"] for r in out])
    SPLIT.write_text(json.dumps(dict(dev_work_ids=sorted(dev), held=sorted(frozen_exclusions()["work_ids"]), files=out), ensure_ascii=False))
    for s in ("train", "dev"):
        f = [r for r in out if r["split"] == s]
        print(s, len(f), "files", len({r["work_id"] for r in f}), "works", flush=True)
    print("streamer files dropped", len(ok) - len(keep), flush=True)
    return out


def cqt(vid):
    import torch
    from live_caught.dataset import decode_audio_16k_mono
    from live_caught.frontend import LogFreqConfig, LogFreqFrontend
    torch.set_num_threads(1)
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    c = fe.log_cqt(decode_audio_16k_mono(COV / f"audio/{vid}.opus"), cmvn=False)
    return vid, np.clip(np.rint(np.asarray(c) * 15), 0, 255).astype(np.uint8).T


def bank():
    path = BANK / "covers.npy"
    if path.exists():
        sys.exit(f"{path} exists")
    files, idx, total = split(), {}, 0
    raw = BANK / "covers.raw.tmp"
    with Pool(6) as pool, open(raw, "wb") as f:  # streamed to disk: the whole bank would not fit the 8 GiB cap safely
        for i, (vid, c) in enumerate(pool.imap(cqt, [r["video_id"] for r in files]), 1):
            assert c.shape[1] == 144, c.shape
            f.write(c.tobytes())
            idx[f"cover:{vid}"] = [total, len(c)]
            total += len(c)
            if i % 200 == 0:
                print(i, "/", len(files), flush=True)
    mm = np.lib.format.open_memmap(path, mode="w+", dtype=np.uint8, shape=(total, 144))
    src = np.memmap(raw, np.uint8, mode="r", shape=(total, 144))
    for a in range(0, total, 1 << 20):
        mm[a:a + (1 << 20)] = src[a:a + (1 << 20)]
    mm.flush()
    raw.unlink()
    (BANK / "covers.json").write_text(json.dumps(idx) + "\n")
    print("done", total, "frames", flush=True)


def pairs():
    """Aligned (cover frame, DB frame) window starts of the training covers, along the Qmax path."""
    sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts")]
    from gate1_bank import HOP, W, active, write_atomic
    ver = ROOT / "artifacts/acappella-verify"
    refs, di = json.loads((ver / "refs.json").read_text())["orig"], json.loads((BANK / "db.json").read_text())
    safe = {k.replace(":", "_"): k for k in di}
    mm, ci = np.load(BANK / "covers.npy", mmap_mode="r"), json.loads((BANK / "covers.json").read_text())
    todo = [r for r in json.loads(SPLIT.read_text())["files"] if r["split"] == "train" and refs.get(r["work_id"]) in safe]
    jobs = [(ROOT / f"artifacts/covers-verify/cov/{r['video_id']}.npz", ver / f"orig/{refs[r['work_id']]}.npz") for r in todo]
    out = []
    with Pool(6) as pool:
        for n, (r, path) in enumerate(zip(todo, pool.imap(_qpath, jobs, chunksize=4)), 1):
            key, ref = f"cover:{r['video_id']}", safe[refs[r["work_id"]]]
            off, length = ci[key]
            mask, anchors = active(np.asarray(mm[off:off + length]).T), []
            for i, j in path[::10]:  # the acceptance rule of gate1_bank.build_acap
                tc, tr = i * 5, j * 5
                near = [(x, y) for x, y in path if i <= x < i + 40]
                if tc + W > length or tr + W > di[ref][1] or not mask[min(len(mask) - 1, tc // HOP)] or len(near) < 18:
                    continue
                if .75 <= (near[-1][1] - near[0][1]) / max(1, near[-1][0] - near[0][0]) <= 1.33:
                    anchors.append([tc, tr])
            if anchors:
                out.append(dict(key=key, ref_key=ref, work_id=r["work_id"], kind=r["kind"], anchors=anchors))
            if n % 200 == 0:
                print(n, "/", len(todo), "anchored", len(out), flush=True)
    write_atomic(BANK / "pairs_covers.json", (json.dumps(out) + "\n").encode())
    print("done", len(out), "files", len({p["work_id"] for p in out}), "works", sum(len(p["anchors"]) for p in out), "anchors", flush=True)


def _qpath(job):
    from gate1_bank import qpath
    return qpath(*job)


def teacher(vids=None, audio=COV / "audio", out=OUT):
    sys.path.insert(0, str(ROOT / "benchmarks/same-db-baselines"))
    import run as R
    torch = (R.select_model("clews"), R.clews_setup())[1]
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
    emb = R.Embedder(R.clews_model(), bs=16)
    out.mkdir(parents=True, exist_ok=True)
    vids = vids or [r["video_id"] for r in json.loads(SPLIT.read_text())["files"]]
    todo = [v for v in vids if not (out / f"{v}.npy").exists()]
    print(len(todo), "files", flush=True)
    with ThreadPoolExecutor(3) as ex:
        for i in range(0, len(todo), 12):
            part = todo[i:i + 12]
            for vid, x in zip(part, ex.map(lambda v: R.decode(audio / f"{v}.opus"), part)):
                d = len(x) / R.SR
                off = np.arange(0, max(0.0, d - 8) + 1e-6, 2.0)
                z = emb.run_starts(x, np.clip(off - R.CENTER, 0, max(0.0, d - R.WIN)))
                tmp = out / f"{vid}.tmp.npy"
                np.save(tmp, z.astype(np.float16))
                tmp.rename(out / f"{vid}.npy")
            if i % 120 == 0:
                print(i + len(part), "/", len(todo), "peak MiB", torch.cuda.max_memory_reserved() >> 20, flush=True)
    print("done", flush=True)


if __name__ == "__main__":
    {"bank": bank, "teacher": teacher, "pairs": pairs, "split": split}[sys.argv[1]]()
