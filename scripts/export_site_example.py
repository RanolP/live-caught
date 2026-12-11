"""Write web/src/example.json, the real matches behind the public page's "How it works" figure.

For every 8 s window in a span of one recording: where the window's closest songs matched.  `hits` holds
[window start in the recording, position in the matched song, 1 if it is the figure's song] for the top candidates.
`wave` is the loudness of each quarter second, 0 to 99.  `range` is where the published timeline places the song.
Embeddings are one string per 8 s window, each number a digit, 0 lowest and 9 highest.  `embed` is an excerpt of the
song's own recording: its loudness 16 times a second and the stored embeddings of its windows, all 128 numbers.
`stream` is the first windows of the span, the first 16 numbers only.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np

from live_caught import dbbuild
from live_caught.dataset import decode_audio_16k_mono
from live_caught.frontend import LogFreqConfig, LogFreqFrontend

ROOT = Path(__file__).resolve().parents[1]


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("cache", type=Path, help="tuning cache directory of the recording")
    ap.add_argument("song_id")
    ap.add_argument("start", type=float)
    ap.add_argument("end", type=float)
    ap.add_argument("--excerpt", type=int, default=60, help="where the excerpt starts in the song, an even second")
    ap.add_argument("--top", type=int, default=3)
    ap.add_argument("--model", type=Path, default=ROOT / "artifacts/cycle3/neg.pt", help="the model the cache was built with")
    ap.add_argument("--works", type=Path, default=ROOT / "artifacts/cycle3/db2/works.jsonl", help="the catalog the database was built from")
    a = ap.parse_args()
    z = np.load(a.cache / "cands.npz")
    ids = z["uuids"]
    hits = []
    for i in range(int(a.start // 2), int(a.end // 2)):
        rows = np.nonzero((z["i"] == i) & (z["c"] == 8))[0]
        for r in rows[np.argsort(-z["s1"][rows], kind="stable")][: a.top]:
            hits.append([i * 2, round(float(z["off"][r])), int(ids[z["u"][r]] == a.song_id)])
    pcm = np.load(ROOT / f"data/demo_vods/{a.cache.name}.16k.f32.npy", mmap_mode="r")[int(a.start * 16000) : int(a.end * 16000)]

    def loudness(x: np.ndarray, size: int) -> list[int]:
        rms = np.sqrt((x.reshape(-1, size) ** 2).mean(1))
        return np.round(rms / rms.max() * 99).astype(int).tolist()

    wave = loudness(pcm, 4000)
    timeline = json.loads((ROOT / f"web/public/timelines/{a.cache.name}.json").read_text(encoding="utf-8"))
    [span] = [[r["start_s"], r["end_s"]] for r in timeline["ranges"]
              if r["label"] == a.song_id and r["start_s"] < a.end and r["end_s"] > a.start]

    fe = LogFreqFrontend(LogFreqConfig(bins_per_octave=24))
    emb, _ = dbbuild.encode_cqt(dbbuild.load_model(a.model), fe, fe.log_cqt(np.array(pcm[: 60 * 16000]), cmvn=False))

    def digits(x: np.ndarray) -> list[str]:
        d = np.clip(np.floor((x / 0.2 + 1) * 5), 0, 9).astype(int)
        return ["".join(map(str, row)) for row in d]

    [work] = [w for w in map(json.loads, a.works.read_text(encoding="utf-8").splitlines()) if w["id"] == a.song_id]
    key = dbbuild.source_key(work["sources"]["original"])
    mid = dbbuild.model_id(a.model)
    vecs, offs = dbbuild.load_emb(dbbuild.emb_path(mid, key), mid)
    rows = [int(np.nonzero(offs == a.excerpt + 2 * i)[0][0]) for i in range(8)]
    audio = decode_audio_16k_mono(dbbuild.opus_path(key), sample_rate=16_000)
    embed = {"title": work["title"]["original"], "start": a.excerpt, "emb": digits(vecs[rows]),
             "wave": loudness(audio[a.excerpt * 16000 : (a.excerpt + 22) * 16000], 1000)}
    out = {"start": a.start, "end": a.end, "song": a.song_id, "range": span, "wave": wave, "hits": hits,
           "embed": embed, "stream": digits(emb[:16, :16])}
    (ROOT / "web/src/example.json").write_text(json.dumps(out, ensure_ascii=False, separators=(",", ":")) + "\n", encoding="utf-8")
    mine = [h for h in hits if h[2]]
    lag = np.array([h[0] - h[1] for h in mine])
    print(len(hits), "hits,", len(mine), "of the song,", int((abs(lag - np.median(lag)) <= 4).sum()), "on one line, starting at", np.median(lag))


if __name__ == "__main__":
    main()
