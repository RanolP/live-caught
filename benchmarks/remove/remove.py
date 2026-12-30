"""Re-MOVE (Yesiler et al., IEEE TASLP 2020) on crema-PCP, as furkanyesiler/setlist_id runs it (AGPL-3.0; method only,
no code copied).  Runs in this directory's uv project (python 3.8, tensorflow-cpu 2.2, keras 2.3.1, pumpp 0.3.2).

Both networks are built here in code and their weights are read with h5py, layer by layer, by name:
  crema chord model (crema 0.1.0 sdist, crema/models/chord/model.h5; keras 2.0.1).  Its model_config carries a Lambda
    layer as marshalled bytecode (keras.backend.squeeze(x, axis=2)); it is never deserialised: the squeeze is written
    here.  Only the trunk and the chord_pitch head are built (the root/bass/tag heads do not feed chord_pitch).
  Re-MOVE (setlist_id data/re-move_256_keras.h5; keras 2.3.1): utils.create_re_move_model, with CustomPReLU and
    AutoPool written as plain layers (setlist_id's AutoPool wraps its maths in a Lambda; the maths is the same).
Neither h5 file is opened with keras.models.load_model or model_from_config, and neither pickle in the crema sdist is
unpickled: the pump's CQTMag parameters (read with pickletools) are passed explicitly.

crema-PCP: pumpp CQTMag(sr 44100, hop 4096, 6 octaves from C1, 3 bins/semitone, log) -> crema -> chord_pitch.T,
(12, T) at 4096/44100 s per frame.  Re-MOVE input: concat(pcp, pcp[:11]) -> (T, 23); embedding 256-d; distance
-cosine (setlist_id pairwise_cosine_distance).

Exactness trick for windows: every Re-MOVE conv is 'valid' and time-invariant, so the trunk output of a window
[s, s+n) equals rows [s, s+n-319) of the trunk output of the whole track.  Windows are embedded by running the trunk
once per track and the AutoPool + Dense + BN head (numpy) per window; `check` verifies this against the full keras
model on real windows.

  R="uv run --project benchmarks/remove python -I"
  $R benchmarks/remove/remove.py fetch               # the two h5 files at pinned sources, sha256-checked
  $R benchmarks/remove/remove.py check FILE          # weight load + window-exactness check on one audio file
  $R benchmarks/remove/remove.py covers80            # Covers80 PCP, embeddings, scores.npz (resumable)
"""
import argparse
import json
import math
import os
import subprocess
import sys
import time
from pathlib import Path

os.environ.setdefault("TF_CPP_MIN_LOG_LEVEL", "2")
import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ART = ROOT / "artifacts/benchmarks/remove"
CREMA_H5 = ART / "crema-0.1.0-sdist/crema-0.1.0/crema/models/chord/model.h5"
REMOVE_H5 = ART / "setlist_id-repo/data/re-move_256_keras.h5"
# (url, sha256): setlist_id at commit 9304dd8 (2021-01-08) and the crema 0.1.0 sdist on PyPI
REMOVE_SRC = ("https://raw.githubusercontent.com/furkanyesiler/setlist_id/9304dd8520d8b4513ebea8b24631538b400c8be2/"
              "data/re-move_256_keras.h5", "7b3eea91303e4fb44b059757acd074fcdddf101fef1c4072d7335a93df6dca67")
CREMA_SRC = ("https://files.pythonhosted.org/packages/17/ee/be87db5e6ec29dc6e2c72b6961ada51b2b6917ebe057bb4e79f5bb1b768d/"
             "crema-0.1.0.tar.gz", "37c78a192a413ef3fd82c9587d8a7cad55a00ea62b062a053c384c8e099c3e9d")
CREMA_H5_SHA = "9e8dab33ecf9422d6d79b103501f3ed91cc90a382e5b32e7b2b77f72f645c04f"
SR = 44100
HOP = 4096
FPS = SR / HOP  # crema frames per second (setlist_id keeps this resolution: hop_in_samples = sr*4096/44100)
RF = 180 + 4 + 4 * 20 + 4 + 4 * 13  # 320: Re-MOVE's receptive field in frames; shorter inputs have no output
COVERS80 = ROOT / "artifacts/benchmarks/covers80"
WIN_S, HOP_S, MAXLEN = 120.0, 5.0, 600.0  # covers80 window rules: 120 s windows (setlist_id ASID segment) at 5 s


def sha256(path):
    import hashlib

    h = hashlib.sha256()
    with open(path, "rb") as f:
        for b in iter(lambda: f.read(1 << 20), b""):
            h.update(b)
    return h.hexdigest()


def cmd_fetch(_a):
    """Download the Re-MOVE h5 and the crema sdist, check both sha256, and take only crema's chord model.h5 out of
    the tarball (nothing else in it is extracted or imported)."""
    import tarfile
    import urllib.request

    tgz = CREMA_H5.parents[4] / "crema-0.1.0.tar.gz"
    for dst, (url, want) in ((REMOVE_H5, REMOVE_SRC), (tgz, CREMA_SRC)):
        dst.parent.mkdir(parents=True, exist_ok=True)
        if not dst.exists():
            urllib.request.urlretrieve(url, dst)
        got = sha256(dst)
        assert got == want, f"{dst}: sha256 {got}, expected {want} ({url})"
    if not CREMA_H5.exists():
        CREMA_H5.parent.mkdir(parents=True, exist_ok=True)
        with tarfile.open(tgz) as t:
            CREMA_H5.write_bytes(t.extractfile("crema-0.1.0/crema/models/chord/model.h5").read())
    got = sha256(CREMA_H5)
    assert got == CREMA_H5_SHA, f"{CREMA_H5}: sha256 {got}, expected {CREMA_H5_SHA}"
    print("ok:", REMOVE_H5, CREMA_H5)


def h5_weights(path, layer):
    """The weight arrays of one layer, in the order of the layer's weight_names attribute."""
    import h5py

    with h5py.File(path, "r") as f:
        g = f["model_weights"] if "model_weights" in f else f
        names = [n.decode() if isinstance(n, bytes) else n for n in g[layer].attrs["weight_names"]]
        return [np.asarray(g[layer][n]) for n in names]


def decode(path, max_s=None, start=None):
    """ffmpeg -> mono float32 at 44.1 kHz (crema's rate; crema itself loads with librosa and resamples with resampy)."""
    cmd = ["ffmpeg", "-v", "error", "-nostdin"]
    if start is not None:
        cmd += ["-ss", f"{start:.3f}"]
    cmd += ["-i", str(path)]
    if max_s is not None:
        cmd += ["-t", f"{max_s:.3f}"]
    cmd += ["-f", "f32le", "-ac", "1", "-ar", str(SR), "-"]
    return np.frombuffer(subprocess.run(cmd, check=True, capture_output=True).stdout, np.float32).copy()


class Models:
    def __init__(self):
        import keras as K
        import tensorflow as tf
        from pumpp.feature import CQTMag

        self.K = K
        # crema/models/chord/pump.pkl, op 'cqt' (pickletools): CQTMag, sr 44100, hop 4096, n_octaves 6, over_sample 3,
        # fmin C1, log True, conv 'tf'
        self.cqt = CQTMag(name="cqt", sr=SR, hop_length=HOP, n_octaves=6, over_sample=3, fmin=None, log=True, conv="tf")
        assert abs(self.cqt.fmin - 32.70319566257483) < 1e-9, self.cqt.fmin
        L = K.layers
        # ---- crema chord trunk + chord_pitch (model.h5 model_config, keras 2.0.1)
        x_in = K.Input(shape=(None, 216, 1), name="cqt/mag")
        x = L.BatchNormalization(axis=-1, epsilon=1e-3, name="batch_normalization_1")(x_in)
        x = L.Conv2D(1, (5, 5), padding="same", activation="relu", name="conv2d_1")(x)
        x = L.Conv2D(36, (1, 216), padding="valid", activation="relu", name="conv2d_2")(x)
        x = SqueezeAxis2(name="lambda_1")(x)
        for i in (1, 2):
            x = L.Bidirectional(L.GRU(128, return_sequences=True, activation="tanh", recurrent_activation="hard_sigmoid",
                                      reset_after=False), merge_mode="concat", name=f"bidirectional_{i}")(x)
        y = L.TimeDistributed(L.Dense(12, activation="sigmoid"), name="chord_pitch")(x)
        self.crema = K.models.Model(x_in, y)
        for n in ("batch_normalization_1", "conv2d_1", "conv2d_2", "bidirectional_1", "bidirectional_2", "chord_pitch"):
            ws = h5_weights(CREMA_H5, n)
            lay = self.crema.get_layer(n)
            assert [w.shape for w in ws] == [tuple(w.shape) for w in lay.get_weights()], (n, [w.shape for w in ws])
            lay.set_weights(ws)
        # ---- Re-MOVE (setlist_id utils.create_re_move_model); trunk = everything up to the last PReLU
        r_in = K.Input(shape=(None, 23, 1), dtype="float32")
        c = L.Conv2D(256, (180, 12), padding="valid", name="conv2d_7")(r_in)
        c = PReLU(name="custom_p_re_lu_6")(c)
        c = L.MaxPooling2D(pool_size=(1, 12), name="max_pooling2d_2")(c)
        for k, (ch, dil) in enumerate([(256, 1), (256, 20), (256, 1), (512, 13)]):
            c = L.Conv2D(ch, (5, 1), dilation_rate=(dil, 1), padding="valid", name=f"conv2d_{8 + k}")(c)
            c = PReLU(name=f"custom_p_re_lu_{7 + k}")(c)
        self.trunk = K.models.Model(r_in, c)
        f = AutoPool(name="auto_pool_2")(c)
        f = L.Reshape((256,), name="reshape_2")(f)
        f = L.Dense(256, use_bias=False, name="dense_2")(f)
        f = L.BatchNormalization(center=False, scale=False, name="batch_normalization_2")(f)
        self.remove = K.models.Model(r_in, f)
        for lay in self.remove.layers:
            if lay.weights:
                ws = h5_weights(REMOVE_H5, lay.name)
                assert [w.shape for w in ws] == [tuple(w.shape) for w in lay.get_weights()], (lay.name, [w.shape for w in ws])
                lay.set_weights(ws)
        self.ap = float(self.remove.get_layer("auto_pool_2").get_weights()[0][0])
        self.W = self.remove.get_layer("dense_2").get_weights()[0]  # (256, 256)
        bn = self.remove.get_layer("batch_normalization_2")
        self.mu, self.var = bn.get_weights()
        self.eps = bn.epsilon
        self.tf = tf

    def pcp(self, y):
        """crema-PCP (12, T) of mono 44.1 kHz audio: pump transform (fix_length, dB re max) -> chord_pitch.T."""
        x = self.cqt.transform(y, SR)["cqt/mag"]  # (1, T, 216, 1)
        return self.crema.predict(x)[0].T.astype(np.float32)

    @staticmethod
    def remove_input(pcp):
        return np.concatenate((pcp, pcp[:11])).T[np.newaxis, :, :, np.newaxis].astype(np.float32)

    def trunk_out(self, pcp):
        """(T - 319, 512) trunk output of a whole PCP (needs T >= 320)."""
        return self.trunk.predict(self.remove_input(pcp))[0, :, 0, :]

    def head(self, h):
        """AutoPool + Dense + BN (inference) on trunk rows h (n, 512) -> (256,), as AutoPool.autopool_w."""
        h = h.astype(np.float64)
        x = h[:, :256] * self.ap
        w = np.exp(x - x.max(0, keepdims=True))
        w /= w.sum(0, keepdims=True)
        z = (w * h[:, 256:]).sum(0) @ self.W
        return ((z - self.mu) / np.sqrt(self.var + self.eps)).astype(np.float32)

    def embed(self, pcp):
        """Whole-input embedding through the keras model (setlist_id get_re_move_emb)."""
        return self.remove.predict(self.remove_input(pcp))[0]


def _layers():
    import keras as K

    class SqueezeAxis2(K.layers.Layer):
        def call(self, x):
            return K.backend.squeeze(x, axis=2)

        def compute_output_shape(self, s):
            return s[:2] + s[3:]

    class PReLU(K.layers.Layer):  # setlist_id CustomPReLU: relu(x) - alpha * relu(-x), alpha (1, 1, 1, C)
        def build(self, s):
            self.alpha = self.add_weight(shape=tuple(1 for _ in s[:-1]) + tuple(s[-1:]), name="alpha", initializer="zeros")
            self.built = True

        def call(self, x):
            return K.activations.relu(x) - self.alpha * K.activations.relu(-x)

        def compute_output_shape(self, s):
            return s

    class AutoPool(K.layers.Layer):  # setlist_id AutoPool.autopool_w
        def build(self, s):
            self.autopool = self.add_weight(shape=(1,), name="autopool", initializer="zeros")
            self.built = True

        def call(self, x):
            i1, i2 = x[:, :, :, :256], x[:, :, :, 256:]
            a = i1 * self.autopool
            sm = K.backend.exp(a - K.backend.max(a, axis=1, keepdims=True))
            w = sm / K.backend.sum(sm, axis=1, keepdims=True)
            return K.backend.squeeze(K.backend.sum(w * i2, axis=1), 1)

        def compute_output_shape(self, s):
            return (s[0], 256)

    return SqueezeAxis2, PReLU, AutoPool


SqueezeAxis2, PReLU, AutoPool = _layers()


def windows(n_frames, win_s=WIN_S, hop_s=HOP_S):
    """[(start, length)] frame windows; one whole-input window when the input is shorter than win_s."""
    wf, hf = int(win_s * FPS), int(hop_s * FPS)
    if n_frames <= wf:
        return [(0, n_frames)]
    k = math.ceil((n_frames - wf) / hf) + 1  # setlist_id num_segments; the last one may be cut by the end
    return [(i * hf, min(wf, n_frames - i * hf)) for i in range(k) if n_frames - i * hf >= RF]


def window_embs(m, pcp, wins):
    h = m.trunk_out(pcp)
    return np.stack([m.head(h[s : s + n - RF + 1]) for s, n in wins])


def cmd_check(a):
    m = Models()
    y = decode(a.file, max_s=200.0)
    pcp = m.pcp(y)
    print("pcp", pcp.shape, "range", float(pcp.min()), float(pcp.max()), "mean per pitch", np.round(pcp.mean(1), 2))
    full = m.embed(pcp)
    h = m.trunk_out(pcp)
    print("whole: keras", full[:4], "numpy head", m.head(h)[:4], "max abs diff", float(np.abs(full - m.head(h)).max()))
    wins = windows(pcp.shape[1], 60.0, 30.0)
    for s, n in wins[:3]:
        kd = m.embed(pcp[:, s : s + n])
        nd = m.head(h[s : s + n - RF + 1])
        print(f"window {s}+{n}: max abs diff {float(np.abs(kd - nd).max()):.2e} norm {np.linalg.norm(kd):.2f}")


def covers80_tracks(C):
    """covers80 run.tracks() for python 3.8 (Path.is_relative_to is 3.9+): same order, same checks."""
    d = C.AUDIO / "coversongs/covers32k"
    l1, l2 = ((d / f"list{k}.list").read_text().split() for k in (1, 2))
    assert len(l1) == len(l2) == 80
    out = []
    for lst, names in ((1, l1), (2, l2)):
        for i, n in enumerate(names):
            assert n.split("/")[0] == (l1 if lst == 2 else l2)[i].split("/")[0]
            p = (d / f"{n}.mp3").resolve()
            assert os.path.commonpath([str(p), str(d.resolve())]) == str(d.resolve()) and p.is_file(), p
            out.append(dict(id=len(out), list=lst, song=n.split("/")[0], clique=i, path=str(p)))
    return out


def cmd_covers80(a):
    sys.path.insert(0, str(ROOT / "benchmarks/covers80"))
    import run as C  # numpy-only helpers of the covers80 harness (tracks, window_rules, both, save_scores)

    T = covers80_tracks(C)
    d = C.EMB / "remove"
    d.mkdir(parents=True, exist_ok=True)
    m = Models()
    t0, done = time.perf_counter(), 0
    for t in T:
        f = d / f"{t['id']:03d}.npz"
        if f.exists():
            continue
        pcp = m.pcp(decode(t["path"], max_s=MAXLEN))
        whole = m.embed(pcp)
        wins = windows(pcp.shape[1])
        np.savez(f, pcp=pcp, whole=whole, win=window_embs(m, pcp, wins), starts=np.array([s for s, _ in wins]))
        done += 1
        if time.perf_counter() - t0 > a.max_min * 60:
            raise SystemExit(f"STOP after {done} tracks at {a.max_min} min; rerun to resume")
    wall = time.perf_counter() - t0
    runs_p = d / "embed_runs.json"
    runs = json.loads(runs_p.read_text()) if runs_p.exists() else []
    runs.append({"wall_s": wall, "tracks": done})
    runs_p.write_text(json.dumps(runs, indent=1))
    Z = [np.load(d / f"{t['id']:03d}.npz") for t in T]
    whole = np.stack([z["whole"] for z in Z]).astype(np.float64)
    nrm = np.linalg.norm(whole, axis=1)
    cos = (whole @ whole.T) / nrm[None, :] / nrm[:, None]  # = -pairwise_cosine_distance
    scores = {r: C.both(s) for r, s in C.window_rules([z["win"] for z in Z]).items()}
    scores["native"] = C.both(cos.astype(np.float32))
    import tensorflow as tf

    C.save_scores("remove", scores, {
        "embed_wall_s": sum(r["wall_s"] for r in runs), "embed_tracks": sum(r["tracks"] for r in runs), "device": "cpu",
        "embed_chunks": len(runs), "native": "whole-track embeddings, cosine (setlist_id pairwise_cosine_distance)",
        "window_s": WIN_S, "hop_s": HOP_S, "maxlen_s": MAXLEN, "windows": int(sum(len(z["win"]) for z in Z)),
        "pcp_frames": int(sum(z["pcp"].shape[1] for z in Z)), "tensorflow": tf.__version__})


# =========================================================================== LiveSingRangeEval (same-db-baselines)

SAME = Path(os.environ.get("LC_BENCH_ARTIFACTS", ROOT / "artifacts/benchmarks/same-db-baselines"))
LCACHE = SAME / "models/remove/cache"  # read by benchmarks/same-db-baselines/run.py native (EXTERNAL["remove"])
VODS = {"3TCowdo4WN4": "A1", "8Xlc9NOKjMY": "A2", "y6AVt4Q3aCg": "test"}
VOD_AUDIO = ROOT / "data/demo_vods"
NAT = ((120.0, 30.0), (180.0, 30.0))  # setlist_id README example segment 120 s / hop 30 s; code default 180 s / 30 s

_W = None


def _winit(threads):
    global _W
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(threads)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    _W = Models()


def _wjob(job):
    kind, key, path, deadline = job
    if time.time() > deadline:
        return key, None
    t = time.perf_counter()
    y = decode(path)
    pcp = _W.pcp(y)
    if kind == "vod":
        out = LCACHE / f"vod_{key}_pcp.npy"
        np.save(str(out) + ".tmp.npy", pcp)
    else:
        out = LCACHE / "refs" / f"{key}.npy"
        e = _W.embed(pcp) if pcp.shape[1] >= RF else np.full(256, np.nan, np.float32)
        np.save(str(out) + ".tmp.npy", np.concatenate([e.astype(np.float32), [pcp.shape[1]]]).astype(np.float32))
    os.replace(str(out) + ".tmp.npy", out)
    return key, (len(y) / SR, time.perf_counter() - t)


def vod_starts(dur, win_s, hop_s):
    """Window starts (s) of benchmarks/same-db-baselines/run.py: every hop_s, plus one flush with the end."""
    last = max(0.0, dur - win_s)
    st = np.arange(0, last + 1e-6, hop_s)
    if st[-1] < last:
        st = np.append(st, last)
    return st


def cmd_lsre(a):
    """Whole-reference embeddings of every DB arrangement's opus file and the VODs' crema-PCP (worker pool, resumable,
    stops submitting at --max-min), then per native window set the (W, arrangements) cosine distances."""
    import multiprocessing as mp

    refs = json.loads((SAME / "shared/refs.json").read_text())
    (LCACHE / "refs").mkdir(parents=True, exist_ok=True)
    keys = {}
    for r in refs:
        keys.setdefault(r["key"], r["opus"])
    deadline = time.time() + a.max_min * 60
    jobs = [("vod", v, str(VOD_AUDIO / f"{v}.opus"), deadline) for v in VODS if not (LCACHE / f"vod_{v}_pcp.npy").exists()]
    jobs += [("ref", k, p, deadline) for k, p in sorted(keys.items()) if not (LCACHE / "refs" / f"{k}.npy").exists()]
    print(f"todo {len(jobs)} ({len(keys)} ref files, {len(VODS)} VODs)", flush=True)
    t0, done, aud = time.perf_counter(), 0, 0.0
    if jobs:
        ctx = mp.get_context("spawn")
        with ctx.Pool(a.procs, initializer=_winit, initargs=(a.threads,)) as pool:
            for key, r in pool.imap_unordered(_wjob, jobs):
                if r is None:
                    continue
                done += 1
                aud += r[0]
                if done % 50 == 0:
                    print(f"{done}/{len(jobs)} {time.perf_counter() - t0:.0f}s audio {aud / 3600:.2f} h", flush=True)
        runs_p = LCACHE / "embed_runs.json"
        runs = json.loads(runs_p.read_text()) if runs_p.exists() else []
        runs.append({"wall_s": time.perf_counter() - t0, "files": done, "audio_s": aud, "procs": a.procs, "threads": a.threads})
        runs_p.write_text(json.dumps(runs, indent=1))
    left = [k for k in keys if not (LCACHE / "refs" / f"{k}.npy").exists()] + \
           [v for v in VODS if not (LCACHE / f"vod_{v}_pcp.npy").exists()]
    if left:
        raise SystemExit(f"STOP: {len(left)} files left after {done} this chunk; rerun to resume")
    # ---- distances
    E = {k: np.load(LCACHE / "refs" / f"{k}.npy") for k in keys}
    arr_ids = np.array([r["arr_id"] for r in refs], np.int64)
    R = np.stack([E[r["key"]][:256] for r in refs]).astype(np.float64)
    bad = ~np.isfinite(R).all(1)
    Rn = R / np.linalg.norm(R, axis=1, keepdims=True)
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(a.threads * a.procs)
    m = Models()
    for v in VODS:
        pcp = np.load(LCACHE / f"vod_{v}_pcp.npy")
        h = m.trunk_out(pcp)
        dur = pcp.shape[1] / FPS
        for win_s, hop_s in NAT:
            st = vod_starts(dur, win_s, hop_s)
            wf = int(win_s * FPS)
            Z = []
            for s in st:
                f0 = int(round(s * FPS))
                n = min(wf, pcp.shape[1] - f0)
                Z.append(m.head(h[f0 : f0 + n - RF + 1]))
            Z = np.stack(Z).astype(np.float64)
            Zn = Z / np.linalg.norm(Z, axis=1, keepdims=True)
            D = 1 - Zn @ Rn.T  # setlist_id pairwise_cosine_distance
            D[:, bad] = np.inf
            np.savez(LCACHE / f"nat_{v}_{int(win_s)}_{int(hop_s)}.npz", starts=st, arr_ids=arr_ids, arr_d=D.astype(np.float32),
                     emb=Z.astype(np.float32))
            print(f"{VODS[v]} {win_s:.0f}/{hop_s:.0f}: {len(st)} windows, refs too short {int(bad.sum())}", flush=True)


def _stat(v):
    return {"median_ms": float(np.median(v)), "min": float(np.min(v)), "max": float(np.max(v)), "n": len(v)}


def cmd_cost(a):
    """CPU one-thread cost of one 120 s window (audio in RAM -> 256-d embedding): crema-PCP and the Re-MOVE network,
    timed separately and end to end, a.runs rounds alternating the three; writes same-db-baselines results/remove/cost.json."""
    import tensorflow as tf

    tf.config.threading.set_intra_op_parallelism_threads(1)
    tf.config.threading.set_inter_op_parallelism_threads(1)
    m = Models()
    y = decode(VOD_AUDIO / "3TCowdo4WN4.opus", max_s=120.0, start=600.0)
    pcp0 = m.pcp(y)
    m.embed(pcp0)  # warm-up
    t = {"full": [], "pcp": [], "net": []}
    for _ in range(a.runs):
        t0 = time.perf_counter(); m.embed(m.pcp(y)); t["full"].append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); m.pcp(y); t["pcp"].append((time.perf_counter() - t0) * 1e3)
        t0 = time.perf_counter(); m.embed(pcp0); t["net"].append((time.perf_counter() - t0) * 1e3)
    pc, pr = m.crema.count_params(), m.remove.count_params()
    st = {k: _stat(v) for k, v in t.items()}
    f = lambda k: f"{st[k]['median_ms']:.0f} ms ({st[k]['min']:.0f}-{st[k]['max']:.0f}, n={st[k]['n']})"  # noqa: E731
    out = {"runs": a.runs, "params_crema": pc, "params_remove": pr, "emb_dim": 256, "cpu1_120s": st["full"],
           "cpu1_120s_pcp_only": st["pcp"], "cpu1_120s_net_only": st["net"], "tensorflow": tf.__version__,
           "lines": [f"Re-MOVE: {pr / 1e6:.2f}M params + crema chord model {pc / 1e6:.2f}M (CQT front end pumpp/librosa, no "
                     f"learned kernel), 256-d; per 120 s window (audio in RAM -> embedding), tensorflow-cpu "
                     f"{tf.__version__}, one thread: {f('full')} (crema-PCP {f('pcp')}, Re-MOVE {f('net')}).",
                     f"Re-MOVE-native per hour of stream: 120 windows of 120 s (30 s hop) -> about "
                     f"{120 * st['full']['median_ms'] / 1e3:.0f} s on one thread recomputing each window (PCP once per "
                     f"stream and the head per window is cheaper); matching = one 256-d dot product per arrangement. "
                     f"Reference DB: 1376 x 256 float32 = {1376 * 256 * 4 / 1e6:.1f} MB."]}
    d = ROOT / "benchmarks/same-db-baselines/results/remove"
    d.mkdir(parents=True, exist_ok=True)
    (d / "cost.json").write_text(json.dumps(out, indent=1))
    print("\n".join(out["lines"]))


def main():
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    p = sub.add_parser("check")
    p.add_argument("file")
    p = sub.add_parser("covers80")
    p.add_argument("--max-min", type=float, default=9.0)
    p = sub.add_parser("lsre")
    p.add_argument("--procs", type=int, default=6)
    p.add_argument("--threads", type=int, default=3)
    p.add_argument("--max-min", type=float, default=8.5)
    p = sub.add_parser("cost")
    p.add_argument("--runs", type=int, default=5)
    a = ap.parse_args()
    {"fetch": cmd_fetch, "check": cmd_check, "covers80": cmd_covers80, "lsre": cmd_lsre, "cost": cmd_cost}[a.cmd](a)


if __name__ == "__main__":
    main()
