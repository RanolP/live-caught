"""Train the singing head on one frozen encoder's pre-head features. A new encoder needs its own head.

  .venv/bin/python scripts/train_singing_head.py --model artifacts/gate1/B3_step15000.pt --out artifacts/singing_head/head_b3.pt

Positives: catalog originals, clean or under speech. Negatives: speech, background music, speech over background music or
karaoke, noise and silence. Every eval work and source in eval/training_exclusions.json is left out.
Data: the uint8 log-CQT bank data/cqt_bank/{db,neg_ko,neg_bgm,neg_noise,neg_speech}.npy, (T, 144), value * 15.
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught.dbbuild import load_model, source_key  # noqa: E402
from live_caught.singing import build_head  # noqa: E402

BANK = ROOT / "data/cqt_bank"
W = 200  # 8 s at 25 fps
ROUNDS, PER_ROUND, EPOCHS = 100, 256, 40


def uniform(n: int, lo: float, hi: float) -> torch.Tensor:
    return torch.rand(n, 1, 1, 1, device="cuda") * (hi - lo) + lo


def over(a: torch.Tensor, b: torch.Tensor, lo: float, hi: float) -> torch.Tensor:
    """`a` with `b` mixed in at lo..hi dB relative to `a`."""
    pa, pb = torch.expm1(a), torch.expm1(b)
    level = lambda p: p.mean((1, 2, 3), keepdim=True) + 1e-3  # noqa: E731
    return torch.log1p(pa + pb * level(pa) / level(pb) * 10 ** (uniform(len(a), lo, hi) / 10))


def device_eq(x: torch.Tensor) -> torch.Tensor:
    """A random 8-point equaliser curve and a -25..+5 dB gain."""
    eq = F.interpolate(torch.randn(len(x), 1, 8, 1, device="cuda") * 3, size=(x.shape[2], 1), mode="bilinear", align_corners=True)
    return torch.log1p(torch.expm1(x) * 10 ** ((eq + uniform(len(x), -25, 5)) / 10))


@torch.no_grad()
def features(model, x: torch.Tensor) -> torch.Tensor:
    out = []
    for c in x.split(256):
        c = (c - c.mean((2, 3), keepdim=True)) / (c.std((2, 3), keepdim=True, unbiased=False) + 1e-4)  # as gpu_batch.encode_gpu
        with torch.autocast("cuda", torch.bfloat16):
            out.append(model.forward_features(c).float())
    return torch.cat(out)


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--model", type=Path, required=True)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f"{a.out} exists")
    model = load_model(a.model)
    torch.manual_seed(a.seed)
    rng = np.random.default_rng(a.seed)

    ex = json.loads((ROOT / "eval/training_exclusions.json").read_text())
    ex_works, ex_keys = set(ex["work_ids"]), set(ex["source_keys"])
    index = json.loads((BANK / "db.json").read_text())
    tracks: dict[str, list] = {"og": [], "mr": []}
    for line in (ROOT / "catalog/works.jsonl").read_text(encoding="utf-8").splitlines():
        w = json.loads(line)
        for label, url in w["sources"].items():
            k = source_key(url)
            if w["id"] not in ex_works and k not in ex_keys and k in index and index[k][1] > 2000:
                tracks["mr" if label.startswith("karaoke") else "og"].append(index[k])
    db = np.load(BANK / "db.npy", mmap_mode="r")
    src = {k: (db, np.array(v)) for k, v in tracks.items()}
    for k in ("ko", "bgm", "noise", "speech"):
        rows = json.loads((BANK / f"neg_{k}.json").read_text()).values()
        src[k] = (np.load(BANK / f"neg_{k}.npy", mmap_mode="r"), np.array([r for r in rows if r[1] > W + 1]))
    print("tracks", {k: len(v[1]) for k, v in src.items()}, flush=True)

    def crop(kind: str, n: int) -> torch.Tensor:
        bank, rows = src[kind]
        margin = 750 if kind == "og" else 0  # skip 30 s at each end: intros and outros carry no voice
        room = rows[:, 1] - W - 2 * margin
        q = rng.choice(len(rows), size=n, p=room / room.sum())
        start = rows[q, 0] + margin + (rng.random(n) * room[q]).astype(int)
        x = np.stack([bank[s:s + W] for s in start])
        return (torch.from_numpy(x).cuda().float() / 15).transpose(1, 2)[:, None]

    def speech(n: int) -> torch.Tensor:
        return torch.cat([crop("ko", n // 2), crop("speech", n - n // 2)])

    xs, ys = [], []
    n = PER_ROUND
    for _ in range(ROUNDS):
        silence = torch.log1p(torch.rand(n // 8, 1, 144, W, device="cuda") * 10 ** uniform(n // 8, -4, 0))
        pos = [crop("og", n), over(crop("og", n), speech(n), -20, -3)]
        neg = [speech(n // 2), crop("bgm", n // 2), over(speech(n // 2), crop("bgm", n // 2), -20, 10),
               over(speech(n // 4), crop("mr", n // 4), -20, -5), crop("noise", n // 8), silence]
        for batch, label in ((pos, 1.0), (neg, 0.0)):
            f = features(model, device_eq(torch.cat(batch)))
            xs.append(f)
            ys.append(torch.full((len(f),), label, device="cuda"))
    x, y = torch.cat(xs), torch.cat(ys)
    net = build_head("mlp", x.shape[1]).cuda()
    opt = torch.optim.AdamW(net.parameters(), 3e-3, weight_decay=1e-3)
    weight = torch.where(y > 0, 0.5 / y.mean(), 0.5 / (1 - y.mean()))
    for _ in range(EPOCHS):
        for b in torch.randperm(len(x), device="cuda").split(2048):
            loss = (F.binary_cross_entropy_with_logits(net(x[b]).flatten(), y[b], reduction="none") * weight[b]).mean()
            opt.zero_grad()
            loss.backward()
            opt.step()
    print(f"train loss {loss.item():.4f}, {len(x)} windows, gpu peak {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.save({"kind": "mlp", "in_dim": x.shape[1], "hidden": 64, "state_dict": {k: v.cpu() for k, v in net.state_dict().items()},
                "meta": {"backbone": a.model.name, "seed": a.seed, "input": "prepool_384_input_of_model.head_8s_shingle"}}, a.out)


if __name__ == "__main__":
    main()
