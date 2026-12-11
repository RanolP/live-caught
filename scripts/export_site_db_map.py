"""Write web/src/dbmap.json, the 2-d map of song embeddings behind step 2 ("Make the database") of the public page.

The figure's song and a random sample of other songs are projected from 128-d to 2-d with UMAP (cosine), which keeps
each song's windows together; PCA blurs them into one cloud.  `x` and `y` are 0 to 999, `s` is the song of each point,
0 for the figure's song.  `mine` lists the points of the 8 windows step 1 shows, in order.  `stream` places the
recording's 8 s windows, 2 s apart from example.json's start, on the same map (step 3); they may fall outside 0 to 999.
`o` is each point's start in its song in seconds.  `stream.top` lists each window's closest points by cosine
similarity in 128-d, closest first, and `names` the songs.

    uv run --with umap-learn python scripts/export_site_db_map.py
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import umap

from live_caught import dbbuild
from live_caught.frontend import LogFreqConfig, LogFreqFrontend

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--db", type=Path, default=ROOT / "artifacts/cycle3/build_db2/m-7c77c8d7fa9d5ed1/db.lcvdb.npz")
    ap.add_argument("--song", default="d840f831-aec9-4c5d-a10c-c82e8a94c8e5")
    ap.add_argument("--others", type=int, default=48, help="how many other songs to show")
    ap.add_argument("--every", type=int, default=2, help="keep every n-th window of the other songs")
    ap.add_argument("--video", default="3TCowdo4WN4", help="the recording of example.json")
    ap.add_argument("--stream-s", type=int, default=100, help="seconds of the recording step 3 embeds")
    ap.add_argument("--model", type=Path, default=ROOT / "artifacts/cycle3/neg.pt", help="the model the database was built with")
    ap.add_argument("--works", type=Path, default=ROOT / "artifacts/cycle3/db2/works.jsonl", help="the catalog the database was built from")
    ap.add_argument("--top", type=int, default=5)
    a = ap.parse_args()
    example = json.loads((ROOT / "web/src/example.json").read_text(encoding="utf-8"))
    z = np.load(a.db, allow_pickle=True)
    sids, offs = z["row_sids"], z["row_offs"]
    me = list(z["song_ids"]).index(a.song)
    others = np.random.default_rng(0).choice(np.setdiff1d(np.unique(sids), [me]), a.others, replace=False)
    rows = np.nonzero(sids == me)[0].tolist()
    for k, s in enumerate(others):
        rows += np.nonzero(sids == s)[0][k % a.every :: a.every].tolist()
    rows = np.array(rows)
    x = z["q_embs"][rows].astype(np.float32)
    x /= np.linalg.norm(x, axis=1, keepdims=True) + 1e-9
    reducer = umap.UMAP(n_neighbors=15, min_dist=0.1, metric="cosine", random_state=0)
    raw = reducer.fit_transform(x)
    lo, span = raw.min(0), np.ptp(raw, 0)
    xy = np.round((raw - lo) / span * 999).astype(int)

    begin = int(example["start"] * 16000)
    pcm = np.load(ROOT / f"data/demo_vods/{a.video}.16k.f32.npy", mmap_mode="r")[begin : begin + a.stream_s * 16000]
    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    emb, _ = dbbuild.encode_cqt(dbbuild.load_model(a.model), fe, fe.log_cqt(np.array(pcm), cmvn=False))
    emb = np.asarray(emb, np.float32)
    emb /= np.linalg.norm(emb, axis=1, keepdims=True) + 1e-9
    sxy = np.round((reducer.transform(emb) - lo) / span * 999).astype(int)
    top = np.argsort(-(emb @ x.T), axis=1, kind="stable")[:, : a.top]
    titles = {w["id"]: w["title"]["original"] for w in map(json.loads, a.works.read_text(encoding="utf-8").splitlines())}
    names = [titles[str(z["song_ids"][i])] for i in [me, *others]]
    song = np.zeros(len(rows), int)
    for k, s in enumerate(others, 1):
        song[sids[rows] == s] = k
    start = example["embed"]["start"]
    mine = [int(np.nonzero((sids[rows] == me) & (offs[rows] == start + 2 * i))[0][0]) for i in range(len(example["embed"]["emb"]))]
    out = {"songs": int(len(z["song_ids"])), "x": xy[:, 0].tolist(), "y": xy[:, 1].tolist(), "s": song.tolist(), "o": [round(float(v), 2) for v in offs[rows]], "mine": mine, "names": names,
           "stream": {"x": sxy[:, 0].tolist(), "y": sxy[:, 1].tolist(), "top": top.tolist()}}
    (ROOT / "web/src/dbmap.json").write_text(json.dumps(out, separators=(",", ":")) + "\n", encoding="utf-8")
    print(len(rows), "points,", a.others + 1, "songs, of", out["songs"], ";", len(emb), "stream windows")


if __name__ == "__main__":
    main()
