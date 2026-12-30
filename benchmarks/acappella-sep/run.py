"""Unaccompanied-singing slice of LiveSingRangeEval: the v0.7.2 stream pipeline on DeFormer's vocals stem.

  uv run python benchmarks/acappella-sep/run.py fetch       # DeFormer code + deformer_s.pt, sha256-checked
  uv run python benchmarks/acappella-sep/run.py parity --seconds 0.5 # CPU fp32: chunked vs unchunked, all stems
  uv run python benchmarks/acappella-sep/run.py parity-gpu  # one 4 s window: GPU bf16 (compiled, eager) vs CPU fp32
  uv run python benchmarks/acappella-sep/run.py probe-rows 32 64 128  # eager GPU peak and s per window per chunk size
  uv run python benchmarks/acappella-sep/run.py separate --excerpt   # 120 s of A1: cost probe + listening files
  uv run python benchmarks/acappella-sep/run.py check-blocks          # 60 s of A1: 20 s blocks vs one call
  uv run python benchmarks/acappella-sep/run.py separate    # full dev VODs -> vocals stem + per-second energies
  uv run python benchmarks/acappella-sep/run.py timelines   # v0.7.2 timelines on the mix and on the vocals stem
  uv run python benchmarks/acappella-sep/run.py score       # site rows, mix vs vocals

Everything heavy goes to artifacts/benchmarks/acappella-sep/ (gitignored). DeFormer weights and stems are
CC BY-NC 4.0: local evaluation only.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
import subprocess
import sys
import time
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / "src"))
sys.path.insert(0, str(ROOT / "scripts"))
OUT = ROOT / "artifacts/benchmarks/acappella-sep"
REPO = OUT / "deformer-repo"
REPO_URL = "https://github.com/facebookresearch/DeFormer"
REPO_SHA = "479901744958475bca09d0c1e52ae088752fb056"
CKPT = OUT / "weights/deformer_s.pt"
CKPT_SHA = "b29e871046261030f0d8a589d7d5f6db57b5779897cd9c0c4ede0c9f18dd2718"
STEMS = OUT / "stems"
REL = ROOT / "artifacts/release"
ASSETS = {  # v0.7.2 reuses the v0.6.0 inputs (scripts/release.py --reuse-assets-from v0.6.0)
    "--model": REL / "cqt_resnet_p_db_only_8s_v0.6.0.pt",
    "--head": REL / "singing_head_v0.6.0.pt",
    "--db": REL / "live_caught_music_db_v0.6.0.lcvdb.npz",
    "--works": REL / "catalog_works_v0.6.0.jsonl",
}
SITE = json.loads((ROOT / "configs/site_timelines.json").read_text(encoding="utf-8"))
VODS = SITE["recordings"]  # {"A1": vid, "A2": vid}
EXCERPT = ("3TCowdo4WN4", 1767.5, 120.0)  # A1, 30 s into its first DB-song range (1737.5-1991.1)
SR = 44100
FRAME = SR  # energies are kept per 1 s frame
BLOCK_S = 300  # separated per block of 300 s plus one window of context on each side
GPU_CAP_GIB = 6.5
CHUNK_ROWS = 128  # compiled: 4.9 GiB peak, 1.52 s per window; 192 OOMs under the 6.5 GiB cap
MAX_LOAD = 12.0


def sha256(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def wait_for_load() -> None:
    while (load := os.getloadavg()[0]) > MAX_LOAD:
        print(f"load {load:.1f} > {MAX_LOAD}: waiting", flush=True)
        time.sleep(60)
    print(f"load {os.getloadavg()}", flush=True)


def cmd_fetch(_a) -> None:
    if not REPO.exists():
        subprocess.run(["git", "clone", "-q", REPO_URL, str(REPO)], check=True)
    subprocess.run(["git", "-C", str(REPO), "checkout", "-q", REPO_SHA], check=True)
    if not CKPT.exists():
        # huggingface_hub reads the local token itself; the model repo is gated.
        code = ("from huggingface_hub import hf_hub_download\n"
                "for f in ['checksums.sha256', 'deformer_s.pt']: hf_hub_download('facebook/DeFormer', f, local_dir=%r)"
                % str(CKPT.parent))
        subprocess.run(["uv", "run", "--no-project", "--with", "huggingface_hub", "python", "-I", "-c", code], check=True)
    listed = dict(line.split()[::-1] for line in (CKPT.parent / "checksums.sha256").read_text().splitlines() if line.strip())
    got = sha256(CKPT)
    if got != listed["deformer_s.pt"] or got != CKPT_SHA:
        raise SystemExit(f"deformer_s.pt sha256 {got} != {listed['deformer_s.pt']} (listed) / {CKPT_SHA} (pinned)")
    print("deformer", REPO_SHA, "deformer_s.pt", got)


def _along(fn, x: "torch.Tensor", dim: int, rows: int, *rest):
    """fn over `rows`-wide slices of x (and of every tensor in rest) along dim, written into one output."""
    n, out = x.shape[dim], None
    for i in range(0, n, rows):
        w = min(rows, n - i)
        y = fn(x.narrow(dim, i, w), *(r.narrow(dim, i, w) for r in rest))
        if out is None:
            out = y.new_empty((*y.shape[:dim], n, *y.shape[dim + 1:]))
        out.narrow(dim, i, w).copy_(y)
    return out


def chunk_attention(model, rows: int, compile: bool = False) -> None:
    """Run DeFormer's attention and MLP blocks `rows` rows at a time along axes they never reduce over.

    ResidualAttention x [N, L, C]: chunks of N. LayerNorm (layers.py:139) and RMSNorm (:54) reduce over the last axis,
    the projections (:119, :124) are per token, the RoPE ids [L, 2] are shared by every row (:120-122), and the SDPA
    softmax runs over L inside one row and head (:123).
    ResidualMLP x [..., C]: chunks of the largest leading axis; LayerNorm and the MLP act on the last axis (:147-155).
    JointFusionLayer._fuse(x, skip) [B, C, Fr, T]: chunks of Fr. Row (b, f) of the joint sequence holds only
    x[b, :, f] and skip[b, :, f] (blocks.py:56), attention and MLP stay inside the row (:57), proj is per token (:58-59).
    """
    import torch
    from deformer.model.blocks import JointFusionLayer
    from deformer.model.layers import ResidualAttention, ResidualMLP

    # compile: torch.compile each per-chunk call (not the loops), so a graph sees at most two shapes per module.
    wrap = (lambda f: torch.compile(f, dynamic=False)) if compile else (lambda f: f)
    if compile:
        torch._dynamo.config.cache_size_limit = max(torch._dynamo.config.cache_size_limit, 256)
        torch._dynamo.config.recompile_limit = max(torch._dynamo.config.recompile_limit, 256)
    for m in model.modules():
        if isinstance(m, ResidualAttention):
            f = wrap(m.forward)
            m.forward = lambda x, f=f: _along(f, x, 0, rows)
        elif isinstance(m, ResidualMLP):
            f = wrap(m.forward)
            m.forward = lambda x, f=f: _along(f, x, max(range(x.dim() - 1), key=lambda d: x.shape[d]), rows)
        elif isinstance(m, JointFusionLayer):
            f = m._fuse  # its attention and MLP are chunked (and compiled) above
            m._fuse = lambda x, skip, f=f: _along(f, x, 2, rows, skip)


def build_model(device: str, rows: int | None, segment_samples: int | None = None, compile: bool = False):
    """DeFormer-S from the pinned checkpoint; segment_samples rebuilds it for another window (ids are not weights)."""
    import torch

    torch.set_num_threads(int(os.getenv("OMP_NUM_THREADS", "4")))
    if sha256(CKPT) != CKPT_SHA:
        raise SystemExit("deformer_s.pt checksum mismatch; run fetch")
    sys.path.insert(0, str(REPO))
    from deformer import load_model
    from deformer.model import DeFormer, DeFormerConfig

    if device == "cuda":
        torch.cuda.set_per_process_memory_fraction(GPU_CAP_GIB * 2**30 / torch.cuda.get_device_properties(0).total_memory)
    if segment_samples is None:
        model = load_model(CKPT, device=device)
    else:
        state = torch.load(CKPT, map_location="cpu", weights_only=True)
        model = DeFormer(DeFormerConfig(**{**state["config"], "segment_samples": segment_samples}))
        model.load_state_dict({k: v.float() for k, v in state["model"].items()})  # strict: no shape-bound weights
        model = model.eval().to(device)
    if rows:
        chunk_attention(model, rows, compile)
    return model


def load_separator(batch_size: int = 1, rows: int | None = None, compile: bool = True):
    model = build_model("cuda", rows, compile=compile)
    from deformer import Separator

    return Separator(model, overlap=0.5, batch_size=batch_size)


def decoder(src: Path, start_s: float | None = None, dur_s: float | None = None) -> subprocess.Popen:
    cmd = ["ffmpeg", "-nostdin", "-v", "error"]
    if start_s is not None:
        cmd += ["-ss", f"{start_s:.3f}", "-t", f"{dur_s:.3f}"]
    cmd += ["-i", str(src), "-ac", "2", "-ar", str(SR), "-f", "f32le", "pipe:1"]
    return subprocess.Popen(cmd, stdout=subprocess.PIPE)


def encoder(dst: Path) -> subprocess.Popen:
    dst.parent.mkdir(parents=True, exist_ok=True)
    return subprocess.Popen(["ffmpeg", "-nostdin", "-v", "error", "-y", "-f", "f32le", "-ar", str(SR), "-ac", "2",
                             "-i", "pipe:0", "-c:a", "pcm_f32le", str(dst)], stdin=subprocess.PIPE)


def read(proc: subprocess.Popen, n: int) -> np.ndarray:
    buf = proc.stdout.read(n * 8)
    return np.frombuffer(buf, dtype=np.float32).reshape(-1, 2).T.copy()


class SmiPeak:
    """Polls nvidia-smi for this process's GPU memory; the driver view includes the CUDA context."""

    def __init__(self):
        import threading
        self.peak, self._stop = 0, threading.Event()
        self._t = threading.Thread(target=self._run, daemon=True)
        self._t.start()

    def _run(self):
        pid = str(os.getpid())
        while not self._stop.wait(0.5):
            out = subprocess.run(["nvidia-smi", "--query-compute-apps=pid,used_memory", "--format=csv,noheader,nounits"],
                                 capture_output=True, text=True).stdout
            for line in out.splitlines():
                p, _, mib = line.partition(",")
                if p.strip() == pid and mib.strip().isdigit():  # WSL reports [N/A]
                    self.peak = max(self.peak, int(mib))

    def stop(self) -> int:
        self._stop.set()
        self._t.join()
        return self.peak


def separate(sep, src: Path, vocals_out: Path | None, start_s=None, dur_s=None, mix_out: Path | None = None,
             block_s: int = BLOCK_S, keep_stems: bool = False) -> dict:
    """Stream src through DeFormer block by block; write the vocals stem and return per-second energies.

    Blocks start on a multiple of the overlap-add hop and carry one window of context each side, so every kept
    sample gets the same windows as one Separator.separate_tensor call over the whole file.
    """
    import torch

    seg = sep.cfg.segment_samples
    hop = int(round(seg * (1 - sep.overlap)))
    assert seg % hop == 0 and (block_s * SR) % hop == 0 and (block_s * SR) % FRAME == 0
    block, ctx = block_s * SR, seg
    vocal_k = sep.cfg.sources.index("vocals")
    dec = decoder(src, start_s, dur_s)
    enc = encoder(vocals_out) if vocals_out else None
    kept = []
    menc = encoder(mix_out) if mix_out else None
    buf = read(dec, block + ctx)  # buf[:, 0] is sample `pos - left`
    pos, left = 0, 0
    eng = {k: [] for k in ("mix", "vocals", "accomp", "stem_sum")}
    torch.cuda.reset_peak_memory_stats()
    smi = SmiPeak()
    t0 = time.perf_counter()
    while buf.shape[1] > left:
        more = read(dec, block + ctx - (buf.shape[1] - left))
        buf = np.concatenate([buf, more], axis=1)
        last = buf.shape[1] - left <= block
        out = sep.separate_tensor(torch.from_numpy(buf)).numpy()  # [K, 2, n]
        keep = slice(left, buf.shape[1] if last else left + block)
        mix, stems = buf[:, keep], out[:, :, keep]
        voc = stems[vocal_k]
        acc = stems.sum(0) - voc
        if enc:
            enc.stdin.write(np.ascontiguousarray(voc.T).tobytes())
        if keep_stems:
            kept.append(stems.copy())
        if menc:
            menc.stdin.write(np.ascontiguousarray(mix.T).tobytes())
        nf = -(-mix.shape[1] // FRAME)

        def frame_energy(x):  # mean square over channels and the frame's samples
            p = np.zeros((x.shape[0], nf * FRAME), dtype=np.float64)
            p[:, :x.shape[1]] = x
            return (p.reshape(x.shape[0], nf, FRAME) ** 2).mean(axis=(0, 2))

        eng["mix"].append(frame_energy(mix))
        eng["vocals"].append(frame_energy(voc))
        eng["accomp"].append(frame_energy(acc))
        eng["stem_sum"].append(sum(frame_energy(stems[k]) for k in range(len(stems)) if k != vocal_k))
        pos += mix.shape[1]
        if last:
            break
        # Next block: keep `ctx` samples before `pos` as left context.
        buf = buf[:, left + block - ctx:]
        left = ctx
        print(f"  {pos / SR / 60:.1f} min  {time.perf_counter() - t0:.0f} s  "
              f"peak {torch.cuda.max_memory_allocated() / 2**20:.0f} MiB", flush=True)
    dec.stdout.close()
    if dec.wait() != 0:
        raise SystemExit(f"ffmpeg decode of {src} failed")
    for p in (enc, menc):
        if p:
            p.stdin.close()
            if p.wait() != 0:
                raise SystemExit("ffmpeg encode failed")
    wall = time.perf_counter() - t0
    smi_peak = smi.stop()
    return {
        "audio_s": pos / SR, "wall_s": wall, "wall_s_per_audio_min": wall / (pos / SR / 60),
        "gpu_peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
        "gpu_peak_reserved_mib": torch.cuda.max_memory_reserved() / 2**20,
        "gpu_peak_nvidia_smi_mib": smi_peak,
        **({"stems": np.concatenate(kept, axis=-1)} if keep_stems else {}),
        "energy": {k: np.concatenate(v) for k, v in eng.items()},
    }


def cmd_separate(a) -> None:
    sep = load_separator(a.batch, a.rows, not a.no_compile)
    STEMS.mkdir(parents=True, exist_ok=True)
    meta = {"deformer_sha": REPO_SHA, "ckpt_sha256": CKPT_SHA, "overlap": sep.overlap, "batch_size": sep.batch_size,
            "chunk_rows": a.rows, "compiled": not a.no_compile, "block_s": BLOCK_S}
    if a.block is not None:  # one BLOCK_S block of A1 from --block seconds, to check the stem before a full run
        jobs = [(f"block{a.block:g}", EXCERPT[0], a.block, float(BLOCK_S))]
    else:
        jobs = [("excerpt", *EXCERPT)] if a.excerpt else [(vid, vid, None, None) for vid in VODS.values()]
    for name, vid, start, dur in jobs:
        wait_for_load()
        src = ROOT / SITE["audio_dir"] / f"{vid}.opus"
        if start is not None:
            r = separate(sep, src, OUT / f"{name}_vocals.wav", start, dur, mix_out=OUT / f"{name}_mix.wav")
        else:
            r = separate(sep, src, STEMS / f"{vid}.vocals.wav")
        np.savez(STEMS / f"{name}.energy.npz", **r.pop("energy"))
        info = {**meta, "vod": vid, "start_s": start, **r}
        (STEMS / f"{name}.json").write_text(json.dumps(info, indent=1) + "\n")
        print(name, json.dumps(info), flush=True)
        if a.excerpt:
            total_min = sum(float(subprocess.check_output(
                ["ffprobe", "-v", "error", "-show_entries", "format=duration", "-of", "csv=p=0",
                 str(ROOT / SITE["audio_dir"] / f"{v}.opus")])) for v in VODS.values()) / 60
            print(f"projected A1+A2: {total_min:.0f} audio min x {r['wall_s_per_audio_min']:.1f} s = "
                  f"{total_min * r['wall_s_per_audio_min'] / 3600:.2f} h", flush=True)


def cmd_check_blocks(a) -> None:
    """Blocked separation must equal one overlap-add call over the same audio (docstring of `separate`)."""
    import torch

    sep = load_separator(a.batch, a.rows, not a.no_compile)
    vid, start, _ = EXCERPT
    src = ROOT / SITE["audio_dir"] / f"{vid}.opus"
    wait_for_load()
    blocked = separate(sep, src, None, start, 60.0, block_s=20, keep_stems=True)["stems"]
    dec = decoder(src, start, 60.0)
    wav = read(dec, 60 * SR)
    dec.stdout.close()
    dec.wait()
    whole = sep.separate_tensor(torch.from_numpy(wav)).numpy()
    assert whole.shape == blocked.shape, (whole.shape, blocked.shape)
    res = {}
    for name, k in (("vocals", sep.cfg.sources.index("vocals")), ("all stems", slice(None))):
        w, b = whole[k].astype(np.float64), blocked[k].astype(np.float64)
        diff = w - b
        res[name] = {"max_abs_diff": float(np.abs(diff).max()),
                     "snr_db": float(10 * np.log10((w ** 2).sum() / max((diff ** 2).sum(), 1e-300)))}
    info = {"vod": vid, "start_s": start, "dur_s": 60.0, "block_s": 20, "batch_size": sep.batch_size,
            "chunk_rows": a.rows, **res}
    (OUT / "check_blocks.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)


def real_window(n: int, start_s: float = EXCERPT[1]):
    import torch

    dec = decoder(ROOT / SITE["audio_dir"] / f"{EXCERPT[0]}.opus", start_s, n / SR + 1)
    wav = read(dec, n + SR)[:, :n]  # drain ffmpeg's extra second
    dec.stdout.close()
    dec.wait()
    assert wav.shape == (2, n), wav.shape
    return torch.from_numpy(wav)[None]


def compare(ref, got) -> dict:
    ref, got = ref.double(), got.double()
    d = ref - got
    snr = lambda r, e: float(10 * np.log10(float((r ** 2).sum()) / max(float((e ** 2).sum()), 1e-300)))  # noqa: E731
    return {"max_abs_diff": float(d.abs().max()), "snr_db": snr(ref, d),
            "min_stem_snr_db": min(snr(ref[:, k], d[:, k]) for k in range(ref.shape[1]))}


def cmd_parity(a) -> None:
    """CPU float32 (autocast is GPU-only, deformer.py:287-289): chunked vs unchunked, all 12 stems.

    The unchunked 4 s forward needs > 20 GB of float32 activations on CPU, so this runs the same weights at a
    shorter native window (--seconds); the chunked axes Fr (186, 616 rows) do not depend on the window length."""
    import resource

    import torch

    n = int(a.seconds * SR)
    model = build_model("cpu", None, n)
    torch.manual_seed(0)
    inputs = {"random_seed0": torch.randn(1, 2, n) * 0.1, "A1_real": real_window(n)}
    with torch.no_grad():
        ref = {k: model(x) for k, x in inputs.items()}
        rss_ref = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20
        chunk_attention(model, a.rows)
        got = {k: model(x) for k, x in inputs.items()}
    info = {"seconds": a.seconds, "chunk_rows": a.rows, "latent_fr_t": model.cfg.latent_shape(),
            "max_rss_gib": rss_ref, **{k: compare(ref[k], got[k]) for k in inputs}}
    (OUT / "parity_cpu.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)


def cmd_parity_gpu(a) -> None:
    """One real 4 s window: chunked GPU (bf16 autocast; compiled and eager) vs chunked CPU float32."""
    import resource

    import torch

    x = real_window(176400)
    g = {}
    for name, comp in (("eager", False), ("compiled", True)):
        gpu = build_model("cuda", a.rows if comp else 32, compile=comp)  # eager OOMs at 128 (probe-rows)
        torch.cuda.reset_peak_memory_stats()
        with torch.no_grad():
            g[name] = gpu(x.cuda()).float().cpu()
        g[name + "_peak_mib"] = torch.cuda.max_memory_allocated() / 2**20
        del gpu
        torch.cuda.empty_cache()
    cpu = build_model("cpu", a.cpu_rows)  # CPU SDPA at 128 rows blew the 8 GiB RSS cap
    with torch.no_grad():
        c = cpu(x)
    k = cpu.cfg.sources.index("vocals")
    v = slice(k, k + 1)
    info = {"chunk_rows": {"compiled": a.rows, "eager": 32, "cpu": a.cpu_rows}, "gpu_peak_alloc_mib": {n: g[n + "_peak_mib"] for n in ("eager", "compiled")},
            "max_rss_gib": resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 2**20,
            "vocals_gpu_eager_vs_cpu_fp32": compare(c[:, v], g["eager"][:, v]),
            "vocals_gpu_compiled_vs_cpu_fp32": compare(c[:, v], g["compiled"][:, v]),
            "vocals_gpu_compiled_vs_gpu_eager": compare(g["eager"][:, v], g["compiled"][:, v]),
            "all_stems_gpu_compiled_vs_cpu_fp32": compare(c, g["compiled"])}
    (OUT / "parity_gpu.json").write_text(json.dumps(info, indent=1) + "\n")
    print(json.dumps(info), flush=True)


def cmd_probe_rows(a) -> None:
    """GPU peak and seconds per 4 s window for each chunk size, batch 1."""
    import torch

    x = real_window(176400).cuda()
    model = build_model("cuda", None)
    for rows in a.rows_list:
        m = model
        from deformer.model.blocks import JointFusionLayer
        from deformer.model.layers import ResidualAttention, ResidualMLP
        for mod in m.modules():  # drop the previous chunking before applying this one
            if isinstance(mod, (ResidualAttention, ResidualMLP)):
                mod.__dict__.pop("forward", None)
            elif isinstance(mod, JointFusionLayer):
                mod.__dict__.pop("_fuse", None)
        chunk_attention(m, rows)
        torch.cuda.empty_cache()
        torch.cuda.reset_peak_memory_stats()
        try:
            with torch.no_grad():
                m(x)
                torch.cuda.synchronize()
                t0 = time.perf_counter()
                for _ in range(3):
                    m(x)
                torch.cuda.synchronize()
            print(json.dumps({"rows": rows, "gpu_peak_alloc_mib": torch.cuda.max_memory_allocated() / 2**20,
                              "s_per_window": (time.perf_counter() - t0) / 3}), flush=True)
        except torch.OutOfMemoryError as e:
            print(json.dumps({"rows": rows, "oom": str(e).splitlines()[0]}), flush=True)


def cmd_timelines(a) -> None:
    from export_site_timelines import export_timelines, work_ids

    env = os.environ | {"PYTHONPATH": os.pathsep.join(filter(None, (str(ROOT / "src"), os.getenv("PYTHONPATH"))))}
    for kind in a.kind:
        raw, out = OUT / "raw" / kind, OUT / "timelines" / kind
        raw.mkdir(parents=True, exist_ok=True)
        out.mkdir(parents=True, exist_ok=True)
        for vid in VODS.values():
            wait_for_load()
            if kind == "mix":
                audio = raw / f"{vid}.opus"  # the builder caches the decoded audio beside this path
                if not audio.exists():
                    audio.symlink_to(ROOT / SITE["audio_dir"] / audio.name)
            else:
                audio = STEMS / f"{vid}.vocals.wav"
            cmd = [sys.executable, "scripts/build_demo_timelines_fast.py", vid, "--audio", str(audio), "--out", str(raw),
                   *[str(x) for kv in ASSETS.items() for x in kv],
                   "--viterbi", *map(str, SITE["viterbi"]), "--tracker", json.dumps(SITE["tracker"]), *SITE["flags"]]
            print(" ".join(cmd), flush=True)
            subprocess.run(cmd, cwd=ROOT, env=env, check=True)
        export_timelines(VODS.values(), raw, ROOT / SITE["baseline"], ASSETS["--works"], {},
                         work_ids(ROOT / "catalog/works.jsonl"), out, model_label=SITE["model_labels"].get("v0.6.0"))


def quality(vid: str, hand) -> dict:
    """Per-second energies over the hand labels: share of DB-song seconds whose vocals stem sits > 20 dB under the
    mixture, and non-vocal vs vocal stem energy over singing seconds (song or Unknown Song)."""
    from live_caught import range_eval as R

    e = np.load(STEMS / f"{vid}.energy.npz")
    t = np.arange(len(e["mix"])) + 0.5
    cls = np.full(len(t), R.NOT_SINGING, dtype=object)
    for h in hand:
        cls[(t >= h.start) & (t < h.end)] = R.label_class(h.label)
    song, sing = cls == "song", cls != R.NOT_SINGING
    tiny = 1e-20
    db = lambda x: 10 * np.log10(x + tiny)  # noqa: E731
    gap = db(e["mix"]) - db(e["vocals"])
    return {
        "song_s": int(song.sum()), "sing_s": int(sing.sum()),
        "song_vocals_20db_below": float((gap[song] > 20).mean()),
        "sing_stem_sum_vs_vocals_db": float(db(e["stem_sum"][sing].sum()) - db(e["vocals"][sing].sum())),
        "sing_accomp_vs_vocals_db": float(db(e["accomp"][sing].sum()) - db(e["vocals"][sing].sum())),
    }


def cmd_score(_a) -> None:
    from score_site_eval import POSITIONS as BOUNDARIES, TRUST, ranges, rows

    clamp = lambda v: max(-1.0, min(1.0, v))  # noqa: E731

    def summary(r):
        trust = np.mean([clamp(r[k]) for k in TRUST])
        bound = np.mean([clamp(r[k]) for k in BOUNDARIES])
        return {**{k: r[k] for k in TRUST}, "Trust": trust, **{k: r[k] for k in BOUNDARIES},
                "Boundaries": bound, "Overall": trust / 2 + bound / 2}

    kinds = ("mix", "vocals")
    per, hands = {}, {}
    for kind in kinds:
        for name, vid in VODS.items():
            p = OUT / "timelines" / kind / f"{vid}.json"
            if not p.exists():
                continue
            d = json.loads(p.read_text(encoding="utf-8"))
            hands[vid] = ranges(d["hand"])
            per.setdefault(kind, {})[name] = rows(hands[vid], ranges(d["ranges"]), float(d["duration_s"]))
    cols = []
    for kind in kinds:
        if kind not in per:
            continue
        rs = per[kind]
        if len(rs) == len(VODS):
            cols.append((f"{kind} mean", summary({k: float(np.mean([r[k] for r in rs.values()])) for k in rs["A1"]})))
        cols += [(f"{kind} {name}", summary(r)) for name, r in rs.items()]
    labels = [*TRUST, "Trust", *BOUNDARIES, "Boundaries", "Overall"]
    print("| Row | " + " | ".join(c for c, _ in cols) + " |")
    print("|---|" + "---:|" * len(cols))
    for k in labels:
        print(f"| {k} | " + " | ".join(f"{s[k] * 100:.1f}" for _, s in cols) + " |")
    q = {name: quality(vid, hands[vid]) for name, vid in VODS.items() if (STEMS / f"{vid}.energy.npz").exists() and vid in hands}
    if q:
        print("\nSeparation, per second of hand-labelled time")
        print("| VOD | DB-song s | vocals > 20 dB under mix | singing s | non-vocal stems vs vocals | accompaniment sum vs vocals |")
        print("|---|---:|---:|---:|---:|---:|")
        for name, r in q.items():
            print(f"| {name} | {r['song_s']} | {r['song_vocals_20db_below'] * 100:.1f}% | {r['sing_s']} | "
                  f"{r['sing_stem_sum_vs_vocals_db']:+.1f} dB | {r['sing_accomp_vs_vocals_db']:+.1f} dB |")


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("fetch")
    s = sub.add_parser("separate")
    s.add_argument("--excerpt", action="store_true", help=f"only {EXCERPT[2]:.0f} s of A1, for cost and listening")
    s.add_argument("--block", type=float, help=f"only the {BLOCK_S} s of A1 starting here (seconds)")
    s.add_argument("--batch", type=int, default=1, help="windows per forward pass")
    s.add_argument("--rows", type=int, default=CHUNK_ROWS, help="attention rows per chunk (chunk_attention)")
    s.add_argument("--no-compile", action="store_true", help="eager per-chunk calls")
    c = sub.add_parser("check-blocks")
    c.add_argument("--batch", type=int, default=1)
    c.add_argument("--rows", type=int, default=CHUNK_ROWS)
    c.add_argument("--no-compile", action="store_true")
    p = sub.add_parser("parity")
    p.add_argument("--seconds", type=float, default=1.0)
    p.add_argument("--rows", type=int, default=7, help="small and odd, so every axis is cut and has a short last chunk")
    g = sub.add_parser("parity-gpu")
    g.add_argument("--rows", type=int, default=CHUNK_ROWS)
    g.add_argument("--cpu-rows", type=int, default=4)
    r = sub.add_parser("probe-rows")
    r.add_argument("rows_list", type=int, nargs="+")
    t = sub.add_parser("timelines")
    t.add_argument("--kind", nargs="+", choices=("mix", "vocals"), default=["mix", "vocals"])
    sub.add_parser("score")
    a = ap.parse_args()
    {"fetch": cmd_fetch, "separate": cmd_separate, "check-blocks": cmd_check_blocks, "parity": cmd_parity,
     "parity-gpu": cmd_parity_gpu, "probe-rows": cmd_probe_rows, "timelines": cmd_timelines, "score": cmd_score}[a.cmd](a)


if __name__ == "__main__":
    main()
