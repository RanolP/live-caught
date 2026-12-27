"""Train the start-of-song net (live_caught.start_net) on synthetic streams.

  .venv/bin/python scripts/train_start_net.py --out artifacts/start_net/v1.pt

Each window: an earlier song's end, waiting music, talk with room reverb and a false start may precede a catalog track that
starts at a known frame. Every eval work and source in eval/training_exclusions.json is left out; a tenth of the works is
kept for validation.
"""
from __future__ import annotations

import argparse
import json
import sys
import zlib
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
from live_caught.dbbuild import source_key  # noqa: E402
from live_caught.start_net import T, StartNet  # noqa: E402

BANK = ROOT / "data/cqt_bank"
dev = "cuda"


def load_sources() -> dict:
    ex = json.loads((ROOT / "eval/training_exclusions.json").read_text())
    ex_works, ex_keys = set(ex["work_ids"]), set(ex["source_keys"])
    index = json.loads((BANK / "db.json").read_text())
    db = np.load(BANK / "db.npy", mmap_mode="r")
    rows: dict[str, list] = {"train": [], "val": []}
    for line in (ROOT / "catalog/works.jsonl").read_text(encoding="utf-8").splitlines():
        w = json.loads(line)
        part = "val" if zlib.crc32(w["id"].encode()) % 10 == 0 else "train"
        for url in w["sources"].values():
            k = source_key(url)
            if w["id"] in ex_works or k in ex_keys or k not in index or index[k][1] < 2500:
                continue
            o, n = index[k]
            loud = np.asarray(db[o:o + 750], np.float32).mean(1) / 15 > 0.2
            if loud.any():
                lead = int(loud.argmax())
                rows[part].append((o + lead, n - lead))
    src = {k: [(db, o, n) for o, n in v] for k, v in rows.items()}
    covers, index = np.load(BANK / "covers.npy", mmap_mode="r"), json.loads((BANK / "covers.json").read_text())
    for c in json.loads((BANK / "pairs_covers.json").read_text()):
        o, n = index[c["key"]]
        if c["work_id"] in ex_works or c["key"] in ex_keys or c["ref_key"] in ex_keys or zlib.crc32(c["work_id"].encode()) % 10 == 0 or n < 2500:
            continue
        loud = np.asarray(covers[o:o + 750], np.float32).mean(1) / 15 > 0.2
        if loud.any():
            src["train"].append((covers, o + int(loud.argmax()), n - int(loud.argmax())))
    for k in ("ko", "bgm", "noise", "speech"):
        src[k] = (np.load(BANK / f"neg_{k}.npy", mmap_mode="r"), np.array(list(json.loads((BANK / f"neg_{k}.json").read_text()).values())))
    # real talk and waiting music: the Not Singing stretches of the draft-labelled streams, 45 s away from every song.
    # A1 and A2, the streams with reviewed boundaries, are the test set and stay out.
    vods, index = np.load(BANK / "vod.npy", mmap_mode="r"), json.loads((BANK / "vod.json").read_text())
    names = sorted(set(index) - set(json.loads((ROOT / "configs/site_timelines.json").read_text())["recordings"].values()))
    for i, v in enumerate(names):
        part = "vod_val" if i % 5 == 4 else "vod_train"
        for r in json.loads((ROOT / f"artifacts/cycle2/gt2/{v}.json").read_text())["ranges"]:
            a, b = int(r["start"] * 25) + 1125, min(int(r["end"] * 25), index[v][1]) - 1125
            if r["label"] == "Not Singing" and b - a > 250:
                src.setdefault(part, []).append((index[v][0] + a, b - a))
    for part in ("vod_train", "vod_val"):
        src[part] = (vods, np.array(src[part]))
        print(part, len(src[part][1]), "stretches", round(src[part][1][:, 1].sum() / 25 / 60), "min")
    return src


class Mixer:
    def __init__(self, src: dict, part: str, seed: int) -> None:
        self.src, self.part, self.g = src, part, np.random.default_rng(seed)

    def fill(self, kind: str) -> np.ndarray:
        bank, rows = self.src[kind]
        out, n = [], 0
        while n < T:
            o, m = rows[self.g.integers(len(rows))]
            s = self.g.integers(max(1, m - T))
            out.append(np.asarray(bank[o + s:o + min(m, s + T)]))
            n += len(out[-1])
        return np.concatenate(out)[:T]

    def voice(self) -> np.ndarray:
        """Talk with its pitch moved by -4..+12 bins (up to six semitones higher)."""
        x, k = self.fill("ko" if self.g.random() < 0.6 else "speech"), int(self.g.integers(-4, 13))
        x = np.roll(x, k, 1)
        x[:, slice(0, k) if k >= 0 else slice(k, None)] = 0
        return x

    def one(self) -> tuple:
        g = self.g
        rows = self.src[self.part]
        bank, o, m = rows[g.integers(len(rows))]
        none = g.random() < 0.08
        s = -int(g.integers(50, 1500)) if none else int(g.integers(0, T - 200))
        song = np.zeros((T, 144), np.uint8)
        a = max(0, s)
        rate = g.uniform(0.85, 1.18) if self.part == "train" else 1.0
        at = ((np.arange(a, T) - s) * rate).astype(int)
        body = np.asarray(bank[o:o + min(m, int((T - s) * rate) + 2)])
        if self.part == "train":  # up to a minor third up or down
            shift = int(g.integers(-6, 7))
            body = np.roll(body, shift, 1)
            body[:, slice(0, shift) if shift >= 0 else slice(shift, None)] = 0
        piece = body[at[at < len(body)]]
        song[a:a + len(piece)] = piece
        gate = np.zeros((4, T), np.float32)  # waiting music, talk, noise, real context
        limit = max(a, 0)
        fake = 0
        if g.random() < 0.25 and s > 200:  # false start: this or another track plays, fades or stops, then the real start
            d = min(int(g.exponential(150)) + 12, s - 20, T - s)
            fake = s - int(g.exponential(100)) - 8  # its end
            if fake - d >= 0:
                if g.random() < 0.6:
                    clip = song[s:s + d].copy()
                else:
                    bank2, o2, m2 = rows[g.integers(len(rows))]
                    at2 = o2 + int(g.integers(0, m2 - d))
                    clip = np.asarray(bank2[at2:at2 + d]).copy()
                if len(clip) == d:
                    n2 = int(g.integers(1, max(2, d // 2)))
                    clip[d - n2:] = clip[d - n2:] * np.linspace(1, 0, n2)[:, None]
                    song[fake - d:fake] = clip
            else:
                fake = 0
        if g.random() < 0.4 and s > 300:  # the end of the previous song
            e = int(g.integers(50, s - 100)) if not fake else 0
            bank2, o2, m2 = rows[g.integers(len(rows))]
            n2 = min(e, m2)
            if n2:
                song[e - n2:e] = np.maximum(song[e - n2:e], np.asarray(bank2[o2 + m2 - n2:o2 + m2]))
        if g.random() < 0.75 and limit > 50:
            r = g.random()
            end = limit if r < 0.15 else (min(T, limit + int(g.integers(10, 500))) if r < 0.25 else int(limit - g.exponential(150)))
            if end > 0:
                gate[0, max(0, end - int(g.integers(100, 1500))):end] = 1
        for ch, rate, stop in ((1, g.choice([0, 0.3, 0.6, 0.9], p=[0.1, 0.3, 0.4, 0.2]), T if g.random() < 0.5 else limit), (2, 0.2, T)):
            t = int(g.integers(0, 50))
            while rate and t < stop:
                on = int(g.exponential(60)) + 8
                gate[ch, t:min(stop, t + on)] = 1
                t += on + int(g.exponential(60 * (1 - rate) / rate)) + 4
        if g.random() < 0.75:  # real context in place of the synthetic waiting music and talk
            r = g.random()
            end = limit if r < 0.25 else (min(T, limit + int(g.exponential(200))) if r < 0.4 else int(limit - g.exponential(75)))
            gate[3, :max(0, end)] = 1
            if g.random() < 0.7:
                gate[:2] = 0
            if g.random() < 0.5:  # the music stops first; the talk layer goes on over silence
                gate[3, max(0, end - int(g.exponential(300))):] = 0
        if s > 60 and g.random() < 0.5:  # the music stops, a few short remarks in the quiet, then the track starts
            quiet = max(0, s - 25 - int(g.exponential(250)))
            gate[:, quiet:s] = 0
            t = quiet + int(g.integers(0, 50))
            while t < s:
                on = int(g.integers(8, 90))
                gate[1 if g.random() < 0.5 else 3, t:min(s - int(g.integers(0, 40)), t + on)] = 1
                t += on + int(g.exponential(50)) + 5
        return song, self.fill("bgm"), self.voice(), self.fill("noise"), self.fill("vod_" + self.part), gate, T if none else s

    @torch.no_grad()
    def batch(self, n: int) -> tuple[torch.Tensor, torch.Tensor]:
        z = [self.one() for _ in range(n)]
        song, bgm, talk, noise, real = (torch.expm1(torch.from_numpy(np.stack([y[i] for y in z])).to(dev).float().transpose(1, 2) / 15) for i in range(5))
        gate = torch.from_numpy(np.stack([y[5] for y in z])).to(dev)
        y = torch.tensor([y[6] for y in z], device=dev)
        u = lambda lo, hi: torch.rand(n, 1, 1, device=dev) * (hi - lo) + lo  # noqa: E731
        db = lambda lo, hi: 10 ** (u(lo, hi) / 10)  # noqa: E731
        lev = lambda p: p.mean((1, 2), keepdim=True) + 1e-3  # noqa: E731
        ref = lev(song)
        talk = talk / lev(talk) * gate[:, 1:2] * ref * db(-12, 10)
        # room reverb: an exponential decay of the talk's power, 0.3-4 s for 60 dB
        k = torch.arange(100, device=dev) / 25
        ir = 10 ** (-6 * k / u(0.3, 4.0)[:, 0]) * (k > 0) * db(-25, -3)[:, 0]
        ir[:, 0] = 1
        nf = 2048
        talk = torch.fft.irfft(torch.fft.rfft(talk, nf) * torch.fft.rfft(ir, nf)[:, None], nf)[..., :T].clamp(min=0)
        mix = song + talk + bgm / lev(bgm) * gate[:, :1] * ref * db(-28, -3) + noise / lev(noise) * gate[:, 2:3] * ref * db(-35, -8)
        mix = mix + real / lev(real) * gate[:, 3:] * ref * db(-12, 8)
        eq = F.interpolate(torch.randn(n, 1, 8, device=dev) * 2.5, size=144, mode="linear", align_corners=True).transpose(1, 2)
        mix = mix * 10 ** ((eq + u(-15, 5)) / 10) + torch.rand_like(mix) * db(-40, -12)
        # a gated microphone: its hiss opens a little before each remark and closes after it
        hold = 2 * int(torch.randint(5, 40, ()).item()) + 1
        mic = F.max_pool1d(gate[:, 1:3].amax(1, keepdim=True), hold, 1, hold // 2) * (u(0, 1) < 0.5)
        mix = mix + torch.rand_like(mix) * mic * db(-25, -3)
        return torch.log1p(mix), y


def evaluate(net: StartNet, mixer: Mixer) -> str:
    net.eval()
    err, none = [], []
    with torch.no_grad(), torch.autocast(dev, torch.bfloat16):
        for _ in range(21):
            x, y = mixer.batch(24)
            q = net(x).float()
            has = y < T
            err.append((q[has, :T].argmax(1) - y[has]).abs().float() / 25)
            none.append((q.argmax(1) == T) == ~has)
    net.train()
    e = torch.cat(err)
    return f"val mean {e.mean():.2f}s median {e.median():.2f}s under 1s {(e < 1).float().mean():.3f} none right {torch.cat(none).float().mean():.3f}"


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--steps", type=int, default=12000)
    ap.add_argument("--seed", type=int, default=0)
    a = ap.parse_args()
    if a.out.exists():
        ap.error(f"{a.out} exists")
    a.out.parent.mkdir(parents=True, exist_ok=True)
    torch.manual_seed(a.seed)
    src = load_sources()
    print({k: len(v if k in ("train", "val") else v[1]) for k, v in src.items()}, flush=True)
    net = StartNet().to(dev)
    print("params", sum(p.numel() for p in net.parameters()), flush=True)
    from concurrent.futures import ThreadPoolExecutor
    train = [Mixer(src, "train", a.seed * 100 + i) for i in range(4)]
    opt = torch.optim.AdamW(net.parameters(), 2e-3, weight_decay=0.05)
    sched = torch.optim.lr_scheduler.OneCycleLR(opt, 2e-3, total_steps=a.steps, pct_start=0.05)
    ema = torch.optim.swa_utils.AveragedModel(net, multi_avg_fn=torch.optim.swa_utils.get_ema_multi_avg_fn(0.999))
    pos = torch.arange(T, device=dev)
    with ThreadPoolExecutor(4) as pool:
        jobs = [pool.submit(m.batch, 24) for m in train]
        for step in range(1, a.steps + 1):
            i = step % 4
            x, y = jobs[i].result()
            jobs[i] = pool.submit(train[i].batch, 24)
            soft = torch.exp(-0.5 * ((pos - y[:, None]) / 2.0) ** 2) * (y[:, None] < T)
            tgt = torch.cat([soft, (y[:, None] == T).float()], 1)
            tgt = tgt / tgt.sum(1, keepdim=True)
            with torch.autocast(dev, torch.bfloat16):
                q = net(x)
            loss = -(tgt * q.float().log_softmax(1)).sum(1).mean()
            opt.zero_grad()
            loss.backward()
            torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
            opt.step()
            sched.step()
            ema.update_parameters(net)
            if step % 1000 == 0 or step == 100:
                print(step, f"loss {loss.item():.3f}", evaluate(ema.module, Mixer(src, "val", 7)), f"gpu {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB", flush=True)
                torch.save({k: v.cpu() for k, v in ema.module.state_dict().items()}, a.out)


if __name__ == "__main__":
    main()
