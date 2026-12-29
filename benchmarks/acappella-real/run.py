"""Stage-1 retrieval of real unaccompanied singing (eval/acappella_test.json) against the release song DB.

For every 2 s step, is the sung work among the first 1 / 5 Stage-1 candidates of the 8 s and 24 s windows?
Accompanied covers of the same works (data/covers) are scored the same way as the reference condition.

  nice -n 19 taskset -c 12-23 uv run python benchmarks/acappella-real/run.py [--model W.pt --db DB.npz --out results/x.json]
"""

import argparse
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

from live_caught import gpu_batch as G
from live_caught.catalog import SongCatalog
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend
from live_caught.models import load_encoder
from live_caught.vectordb import ExternalVectorDB

ROOT = Path(__file__).resolve().parents[2]
HERE = Path(__file__).parent
REL = ROOT / "artifacts/release"
# the same performance uploaded twice; the first upload is scored
DUPLICATES = {"P02L99SRW9E", "5Zj-oJg0Wlo", "9zKDFx5gA8U"}
CTX = (8, 24)  # context seconds, cut into the DB's windows (8 s ones when the context is shorter) at a 2 s hop


def read(p):
    return [json.loads(l) for l in p.read_text(encoding="utf-8").splitlines() if l.strip()]


def audio(folder: Path, vid: str) -> Path | None:
    return next((p for p in (ROOT / folder / "audio").rglob(f"{vid}.*") if p.suffix != ".json"), None)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", type=Path, default=REL / "cqt_resnet_p_db_only_8s_v0.6.0.pt")
    ap.add_argument("--db", type=Path, default=REL / "live_caught_music_db_v0.6.0.lcvdb.npz")
    ap.add_argument("--works", type=Path, default=REL / "catalog_works_v0.6.0.jsonl")
    ap.add_argument("--out", type=Path, default=HERE / "results/livecaught.json")
    ap.add_argument("--db-from-bank", action="store_true")
    ap.add_argument("--deformer-heldout", action="store_true")
    ap.add_argument("--win-f", type=int, default=200, help="DB window in frames of 40 ms, with --db-from-bank")
    a = ap.parse_args()
    if not a.db_from_bank and (a.model == ap.get_default("model")) != (a.db == ap.get_default("db")):
        ap.error("--model and --db go together: the DB must be embedded with the same encoder")

    test = json.loads((ROOT / "eval/acappella_test.json").read_text())["queries"]
    works = {q["work_id"] for q in test}
    rows = [("acappella", q["work_id"], q["video_id"], Path("data/covers_acappella")) for q in test if q["video_id"] not in DUPLICATES]
    rows += [("accompanied", r["work_id"], r["video_id"], Path("data/covers"))
             for r in read(ROOT / "data/covers/manifest.jsonl") if r["work_id"] in works and r["cover_kind"] in ("utattemita", "vocal_cover_ko")]

    # linked works (another version of the same song) count as the same song
    parent = {}
    def find(x):
        while parent.get(x, x) != x:
            x = parent[x]
        return x
    for name, l, r in (("merges", "from", "to"), ("relations", "from", "to"), ("dupe_candidates", "a", "b")):
        for e in read(ROOT / f"catalog/{name}.jsonl"):
            if e.get("kind", "version_of") == "version_of" or name != "relations":
                parent[find(e[l])] = find(e[r])

    total_mem = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1.0, 3.8 * 2**30 / total_mem))
    model = load_encoder(a.model, "cuda").eval()
    if a.db_from_bank:
        bank = ROOT / "data/cqt_bank/db.npy"
        bank_idx = json.loads((ROOT / "data/cqt_bank/db.json").read_text())
        from types import SimpleNamespace
        from live_caught.dbbuild import source_key
        catalog_rows = [json.loads(l) for l in (ROOT / "artifacts/cycle2/db/works.jsonl").read_text().splitlines() if l]
        key_work = {source_key(url): w["id"] for w in catalog_rows for url in (w.get("sources") or {}).values() if source_key(url)}
        offsets, song_ids, arrangement_ids = [], [], []
        keys = list(bank_idx)
        canonical = {key: find(key_work.get(key, key)) for key in keys}
        canonical_ids = {song: i for i, song in enumerate(sorted(set(canonical.values())))}
        for n, key in enumerate(keys):
            start, length = bank_idx[key]
            starts = np.arange(0, max(1, length - a.win_f + 1), 50)
            offsets.extend((starts / 25).tolist())
            song_ids.extend([canonical_ids[canonical[key]]] * len(starts))
            arrangement_ids.extend([n] * len(starts))
        vectors = []
        mem = np.load(bank, mmap_mode="r")
        for key in keys:
            start, length = bank_idx[key]
            cqt = torch.from_numpy(np.asarray(mem[start:start + length]).copy()).float().div_(15).cuda()
            starts = torch.arange(0, max(1, length - a.win_f + 1), 50, device="cuda")
            chunks = []
            with torch.no_grad():
                for st in starts.split(256):
                    frame = (st[:, None] + torch.arange(a.win_f, device="cuda")).clamp_(max=length - 1)
                    x = cqt[frame].transpose(1, 2)[:, None]
                    x = (x - x.mean((2, 3), keepdim=True)) / (x.std((2, 3), keepdim=True) + 1e-5)
                    with torch.autocast("cuda", dtype=torch.bfloat16): chunks.append(model(x).float().cpu().numpy())
            vectors.append(np.concatenate(chunks))
        from types import SimpleNamespace
        idx = SimpleNamespace(embeddings=np.concatenate(vectors), song_ids=np.asarray(song_ids),
                              arrangement_ids=np.asarray(arrangement_ids), offsets_s=np.asarray(offsets),
                              idx_to_canonical_id={i: s for s, i in canonical_ids.items()},
                              s1_scale=1.0, s1_offset=0.0)
    else:
        idx = ExternalVectorDB.load(a.db).to_shingle_index(SongCatalog.load(a.works))
    _, hub = G.db_setup(idx)
    s1 = G.Stage1Index(idx, hub)
    group = {s: find(u) for s, u in idx.idx_to_canonical_id.items()}
    in_db = set(group.values())

    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))

    out, skipped = [], defaultdict(list)
    for cond, wid, vid, folder in rows:
        path = audio(folder, vid)
        if find(wid) not in in_db or path is None:
            skipped[cond + (":no_audio" if path is None else ":not_in_db")].append(vid)
            continue
        cqt = torch.from_numpy(fe.log_cqt(decode_audio_16k_mono(path), cmvn=False))
        n = max(1, (cqt.shape[1] - 200) // 50 + 1)
        found = {w: s1.rows(G.encode_gpu(model, None, cqt, win_f=w)[0]) for w in {min(a.win_f, c * 25, cqt.shape[1]) for c in CTX}}
        rec = {"cond": cond, "work_id": wid, "video_id": vid, "steps": n}
        for c in CTX:
            w = min(a.win_f, c * 25, cqt.shape[1])
            sid = s1.candidates(found[w], (c * 25 - w) // 50 + 1)[0].cpu().numpy()[: max(1, n - (c - 8) // 2)]
            hit = np.array([[s >= 0 and group[int(s)] == find(wid) for s in r] for r in sid])
            rec[f"top1_{c}s"], rec[f"top5_{c}s"] = float(hit[:, 0].mean()), float(hit[:, :5].any(1).mean())
        out.append(rec)

    summary = {}
    for cond in ("acappella", "accompanied"):
        r = [x for x in out if x["cond"] == cond]
        by = defaultdict(list)
        for x in r:
            by[x["work_id"]].append(x)
        # every work weighs the same, whatever its number of files
        summary[cond] = {"files": len(r), "works": len(by)}
        pick = np.random.default_rng(0).integers(0, len(by), (10_000, len(by)))
        for k in ("top1_8s", "top5_8s", "top1_24s", "top5_24s"):
            m = 100 * np.array([np.mean([x[k] for x in v]) for v in by.values()])
            # 95% interval from resampling works, since files of one work are not independent
            summary[cond][k] = [round(float(z), 1) for z in (m.mean(), *np.percentile(m[pick].mean(1), (2.5, 97.5)))]
    deformer = []
    if a.deformer_heldout:
        held = works
        seen = set()
        for r in read(ROOT / "data/vocals_deformer/manifest.jsonl"):
            wid = r["work_id"]
            if wid not in held or wid in seen or find(wid) not in in_db: continue
            p = ROOT / "data/vocals_deformer" / (r["key"].replace(":", "_") + ".flac")
            if not p.exists(): continue
            seen.add(wid)
            cqt = torch.from_numpy(fe.log_cqt(decode_audio_16k_mono(p), cmvn=False))
            emb, _ = G.encode_gpu(model, None, cqt)
            cand_rows = s1.rows(emb)
            sid = s1.candidates(cand_rows, 1)[0].cpu().numpy()[:max(1,len(emb))]
            hit = np.array([[s >= 0 and group[int(s)] == find(wid) for s in row] for row in sid])
            deformer.append({"work_id":wid,"video_id":r["key"],"top5_8s":float(hit[:,:5].any(1).mean())})
        if len({r["work_id"] for r in deformer}) != 50:
            raise RuntimeError(f"expected one DeFormer clip for each of 50 held-out works, got {len({r['work_id'] for r in deformer})}")
        deformer_score = 100 * float(np.mean([r["top5_8s"] for r in deformer]))
        real_score = summary["acappella"]["top5_8s"][0]
        ratio = real_score / deformer_score if deformer_score else float("inf")
        summary["deformer_heldout"] = {"files":len(deformer),"works":len({r["work_id"] for r in deformer}),
                                        "top5_8s":round(deformer_score,1),"real_to_deformer_ratio":round(ratio,3)}
    a.out.parent.mkdir(parents=True, exist_ok=True)
    a.out.write_text(json.dumps({"model": a.model.name, "db": "data/cqt_bank/db.npy" if a.db_from_bank else a.db.name,
                                 "summary": summary, "skipped": skipped, "files": out, "deformer_files": deformer},
                                ensure_ascii=False, indent=1) + "\n")
    print(json.dumps(summary, indent=1), {k: len(v) for k, v in skipped.items()})
    print("peak GPU MiB", torch.cuda.max_memory_reserved() // 2**20)


main()
