"""Put a new encoder's Stage-1 scores on the reference encoder's scale, so the tracker keeps its thresholds.

  .venv/bin/python scripts/calibrate_stage1.py --model artifacts/gate1/B3_step15000.pt

Needs both DBs compiled by scripts/build_db.py and the uint8 log-CQT of the 17 labelled dev streams (data/cqt_bank/vod.npy).
Two medians of the 8 s Stage-1 score are matched: the best score while nobody sings, and the right song's score while it is
sung. Writes [scale, offset] for the model id to configs/stage1_scale.json; run `build_db.py compile` again afterwards.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught import gpu_batch as GB  # noqa: E402
from live_caught import range_eval as R  # noqa: E402
from live_caught.catalog import SongCatalog  # noqa: E402
from live_caught.dbbuild import model_id  # noqa: E402
from live_caught.models import load_encoder  # noqa: E402
from live_caught.stream_replay import CTX  # noqa: E402
from live_caught.vectordb import ExternalVectorDB  # noqa: E402

BANK = ROOT / "data/cqt_bank"
LABELS = ROOT / "artifacts/cycle2/gt2"
CONFIG = ROOT / "configs/stage1_scale.json"
REFERENCE = ROOT / "artifacts/release/cqt_resnet_p_db_only_8s_v0.6.0.pt"
FAST_C, FPS = 5, 25  # the fast-lock context of build_demo_timelines_fast.py


def db_path(model: Path) -> Path:
    return ROOT / "artifacts/build" / model_id(model) / "db.lcvdb.npz"


def streams() -> dict[str, np.ndarray]:
    """Log-CQT (144, T) of each dev stream."""
    bank = np.load(BANK / "vod.npy", mmap_mode="r")
    return {v: np.asarray(bank[a:a + n]).T.astype(np.float32) / 15 for v, (a, n) in json.loads((BANK / "vod.json").read_text()).items()}


def hand(video: str, known: set[str]) -> tuple[list[R.Range], float]:
    """Hand labels; a song outside the DB counts as Unknown Song."""
    g = json.loads((LABELS / f"{video}.json").read_text(encoding="utf-8"))
    label = lambda x: x if x in known or R.label_class(x) != "song" else R.UNKNOWN  # noqa: E731
    return [R.Range(r["start"], r["end"], label(r["label"])) for r in g["ranges"]], float(g["duration_s"])


def song_names(idx) -> np.ndarray:
    return np.array([idx.idx_to_canonical_id.get(s, "") for s in range(int(idx.song_ids.max()) + 1)])


def stage1_tables(model, idx, cqts: dict[str, np.ndarray]) -> dict[str, dict]:
    """prepare_vod output of every stream, on the CPU."""
    s1 = GB.Stage1Index(idx, GB.db_setup(idx)[1])
    out = {}
    for v, x in cqts.items():
        q = torch.from_numpy(x)
        emb = GB.encode_gpu(model, None, q)[0]
        fast = GB.encode_gpu(model, None, q, win_f=FAST_C * FPS)[0][:len(emb)]
        t = GB.prepare_vod(s1, q.cuda(), emb, {FAST_C: 1} | dict(CTX), {FAST_C: fast})
        out[v] = {c: tuple(y.cpu() for y in z) for c, z in t.items()}
    del s1
    torch.cuda.empty_cache()
    return out


def anchors(tables: dict[str, dict], idx) -> tuple[float, float]:
    """Median 8 s Stage-1 score of (the top candidate over Not Singing, the right song while it is sung)."""
    names, neg, pos = song_names(idx), [], []
    for v, t in tables.items():
        sid, score = t[8][2].numpy(), t[8][5].numpy()
        ranges, dur = hand(v, set(names))
        grid = R._grid_labels(ranges, int(round(dur / 0.1)))
        for k in range(min(len(sid), (len(grid) - 41) // 20 + 1)):
            truth = grid[(2 * k + 4) * 10]  # the middle of the 8 s window
            ok = sid[k] >= 0
            if truth == R.NOT_SINGING and ok.any():
                neg.append(score[k][ok].max())
            elif R.label_class(truth) == "song":
                right = ok & (names[np.maximum(sid[k], 0)] == truth)
                if right.any():
                    pos.append(score[k][right].max())
    return float(np.median(neg)), float(np.median(pos))


def measure(model_path: Path, cqts, cat) -> tuple[float, float]:
    db = ExternalVectorDB.load(db_path(model_path), expect_model_id=model_id(model_path))
    db.s1_scale, db.s1_offset = 1.0, 0.0  # measure raw scores, also on an already calibrated DB
    idx = db.to_shingle_index(cat)
    return anchors(stage1_tables(load_encoder(model_path, "cuda").eval(), idx, cqts), idx)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    a = ap.parse_args()
    torch.cuda.set_per_process_memory_fraction(3.0 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    cat, cqts = SongCatalog.load(ROOT / "catalog/works.jsonl"), streams()
    ref, new = measure(REFERENCE, cqts, cat), measure(a.model, cqts, cat)
    scale = (ref[1] - ref[0]) / (new[1] - new[0])
    value = [round(scale, 4), round(ref[0] - scale * new[0], 4)]
    print(f"not singing / right song: reference {ref[0]:.4f} / {ref[1]:.4f}, model {new[0]:.4f} / {new[1]:.4f} -> scale, offset {value}")
    config = json.loads(CONFIG.read_text())
    config[model_id(a.model)] = value
    CONFIG.write_text(json.dumps(config, indent=2) + "\n")


if __name__ == "__main__":
    main()
