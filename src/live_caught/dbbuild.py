"""DB build pipeline (docs/db-build.md): prepare (opus) -> embed (per-source vectors) -> compile (.lcvdb.npz).

Caches are keyed by source video id, never by work id:
  data/opus/<key>.opus                       private local audio cache (never published)
  data/emb/<model_id>/<key>.npz              rows: source, model_id, offsets, float32 vectors (no metadata)
  data/s2/<dsp_version>/<key>.npy            packed int8 Stage-2 track (model-free DSP)
  data/levels/<levels_version>/<key>.npy     packed 2-bit band-level rows (model-free, position.py)
Source key: ``yt:<id>`` (YouTube) or ``nico:<smNNN>`` (nicovideo); filenames replace ':' with '_'.
Heavy deps (torch) are imported lazily so worker processes stay light.
"""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path

import numpy as np

from .frontend import BPO, HOP_S, NORM_EPS, WINDOW_S, zscore_windows  # noqa: F401  (re-exported)

ROOT = Path(__file__).resolve().parents[2]
DATA = ROOT / "data"
BASE_C = 32
EMBED_DIM = 128

_YT = re.compile(r"(?:youtube\.com/(?:watch\?(?:.*&)?v=|shorts/|embed/|live/)|youtu\.be/)([A-Za-z0-9_-]{11})")
_NICO = re.compile(r"(?:nicovideo\.jp/watch/|nico\.ms/)((?:sm|nm|so)\d+)")


class ModelIdMismatch(RuntimeError):
    pass


def source_key(url: str) -> str | None:
    m = _YT.search(url)
    if m:
        return f"yt:{m.group(1)}"
    m = _NICO.search(url)
    if m:
        return f"nico:{m.group(1)}"
    return None


def key_file(key: str) -> str:
    return key.replace(":", "_")


def catalog_sources(works_path: Path) -> tuple[dict[str, str], list[str]]:
    """Return ({source_key: url}, [unkeyable urls]) over every work's `sources` map."""
    out: dict[str, str] = {}
    bad: list[str] = []
    for line in Path(works_path).read_text(encoding="utf-8").splitlines():
        if not line.strip():
            continue
        for url in (json.loads(line).get("sources") or {}).values():
            k = source_key(url)
            if k is None:
                bad.append(url)
            else:
                out.setdefault(k, url)
    return out, bad


def opus_path(key: str, data: Path = DATA) -> Path:
    return data / "opus" / f"{key_file(key)}.opus"


def frontend_config() -> dict:
    from .frontend import LogFreqConfig

    return dict(LogFreqConfig(bins_per_octave=BPO).__dict__)


def model_id(weights: Path) -> str:
    """Hash of the weights plus everything that shapes the vectors."""
    import torch

    try:
        cover = "neck.0.block.0.weight" in torch.load(weights, map_location="cpu", weights_only=True)
    except Exception:  # not a checkpoint; its bytes still identify it
        cover = False
    h = hashlib.sha256()
    with open(weights, "rb") as f:
        for chunk in iter(lambda: f.read(1 << 20), b""):
            h.update(chunk)
    spec = {
        "weights_sha256": h.hexdigest(),
        "arch": "CQTResNetCover" if cover else "CQTResNetPrecision",
        "base_c": BASE_C,
        "frontend": frontend_config(),
        "cmvn": False,
        "window_s": WINDOW_S,
        "hop_s": HOP_S,
        "shingle_norm": f"zscore eps={NORM_EPS}",
        "autocast": "bf16",
        "embed_dim": EMBED_DIM,
    }
    return "m-" + hashlib.sha256(json.dumps(spec, sort_keys=True).encode()).hexdigest()[:16]


def dsp_version() -> str:
    from . import signals

    h = hashlib.sha256(Path(signals.__file__).read_bytes())
    h.update(json.dumps(frontend_config(), sort_keys=True).encode())
    return "dsp-" + h.hexdigest()[:12]


def levels_version() -> str:
    from . import position

    h = hashlib.sha256(Path(position.__file__).read_bytes())
    h.update(json.dumps(frontend_config(), sort_keys=True).encode())
    return "lv-" + h.hexdigest()[:12]


def levels_path(ver: str, key: str, data: Path = DATA) -> Path:
    return data / "levels" / ver / f"{key_file(key)}.npy"


def emb_path(mid: str, key: str, data: Path = DATA) -> Path:
    return data / "emb" / mid / f"{key_file(key)}.npz"


def s2_path(dsp: str, key: str, data: Path = DATA) -> Path:
    return data / "s2" / dsp / f"{key_file(key)}.npy"


def _atomic_save(path: Path, saver) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_name(path.name + ".tmp")
    with open(tmp, "wb") as f:
        saver(f)
    tmp.replace(path)


def save_emb(path: Path, key: str, mid: str, vecs: np.ndarray, offs: np.ndarray) -> None:
    _atomic_save(path, lambda f: np.savez(f, source=np.array(key), model_id=np.array(mid), vecs=vecs.astype(np.float32), offs=offs.astype(np.float32)))


def load_emb(path: Path, mid: str | None = None) -> tuple[np.ndarray, np.ndarray]:
    d = np.load(path)
    if mid is not None and str(d["model_id"]) != mid:
        raise ModelIdMismatch(f"{path}: row model id {d['model_id']} != {mid}")
    return d["vecs"], d["offs"]


def save_s2(path: Path, packed: np.ndarray) -> None:
    _atomic_save(path, lambda f: np.save(f, packed))


# ---- worker side (CPU: decode + CQT + Stage-2) ----
_FE = None


def _init_worker() -> None:
    global _FE
    from .frontend import LogFreqConfig, LogFreqFrontend

    _FE = LogFreqFrontend(LogFreqConfig(bins_per_octave=BPO))


def cqt_from_opus(path: Path, fe=None) -> np.ndarray:
    from .dataset import decode_audio_16k_mono

    fe = fe or _FE
    return fe.log_cqt(decode_audio_16k_mono(path, sample_rate=16_000), cmvn=False)


def worker_job(args) -> tuple[str, np.ndarray | None, np.ndarray | None, np.ndarray | None, str | None]:
    """(key, opus path, need_s2, need_levels) -> (key, cqt, packed s2 or None, packed level rows or None, error)."""
    key, path, need_s2, need_levels = args
    try:
        cqt = cqt_from_opus(Path(path))
        if cqt.shape[1] < 200:
            return key, None, None, None, "short"
        s2 = None
        if need_s2:
            from .signals import extract_multisignal
            from .vectordb import pack_multisignal_int8

            s2 = pack_multisignal_int8(extract_multisignal(cqt))
        levels = None
        if need_levels:
            import torch

            from .position import level_rows, pack_rows, quantize_rows

            torch.set_num_threads(1)
            levels = pack_rows(quantize_rows(level_rows(torch.from_numpy(np.asarray(cqt)))).numpy())
        return key, cqt, s2, levels, None
    except Exception as e:  # decode failure etc.
        return key, None, None, None, f"{type(e).__name__}: {str(e)[:200]}"


# ---- GPU side ----
def load_model(weights: Path, gpu_gb: float = 3.0):
    import torch

    from .models import load_encoder

    if gpu_gb:
        total = torch.cuda.get_device_properties(0).total_memory / 2**30
        torch.cuda.set_per_process_memory_fraction(min(1.0, gpu_gb / total))
    return load_encoder(weights, "cuda").eval()


def encode_cqt(model, fe, cqt: np.ndarray, batch: int = 128) -> tuple[np.ndarray, np.ndarray]:
    """Shingle (8 s / 2 s hop), per-shingle z-score, model, in GPU batches. Returns (float32 vecs, offsets_s)."""
    import torch

    shingles, offsets = fe.slice_shingles(cqt, window_s=WINDOW_S, hop_s=HOP_S)
    outs = []
    with torch.no_grad():
        for i in range(0, len(shingles), batch):
            x = torch.from_numpy(zscore_windows(shingles[i : i + batch])[:, None, :, :]).cuda()
            with torch.autocast(device_type="cuda", dtype=torch.bfloat16):
                z = model(x)
            outs.append(z.float().cpu().numpy())
    return np.concatenate(outs, axis=0), offsets
