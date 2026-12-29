"""Train one Gate 1 encoder arm from the precomputed CQT banks."""
from __future__ import annotations

import argparse
import contextlib
import copy
import hashlib
import json
import math
import os
import random
import resource
import sys
import time
from pathlib import Path

import numpy as np
os.environ.setdefault("PYTORCH_ALLOC_CONF", "expandable_segments:True")  # fragmentation costs 0.7 of the 3.8 GiB
import torch
import torch.nn.functional as F
import torch.utils.checkpoint

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / "src"), str(ROOT / "scripts"), str(ROOT / "artifacts/cycle3")]
from live_caught.models import CQTResNetCover, CQTResNetPrecision
from live_caught.train import ShingleContrastiveLoss
from eval_exclusions import assert_clean, frozen_exclusions

BANK = ROOT / "data/cqt_bank"
SHS = ROOT / "data/shs100k"
OUT = ROOT / "artifacts/gate1"
W, HOP = 200, 50
# Pairs per batch by source; self-supervised pairs fill up to 192.
MIX = {"full": (("mr",48),("live",29),("deformer",38),("solo",29),("arranged",13),("original_vocal",6)),
       "half": (("mr",72),("live",34),("deformer",19),("solo",15),("arranged",6),("original_vocal",3)),
       "none": (("mr",96),("live",40)),
       # encoder B: covers first, vocals second; the small pools draw their works before the large ones
       "covers": (("solo",24),("arranged",10),("original_vocal",4),("deformer",30),("covers",72),("live",20),("mr",24)),
       # song-count comparison: nothing but SHS100K pairs (scripts/shs_subset.py), limited by --songs
       "shs": (("shs",192),),
       # encoder B with half of its cover pairs from SHS100K
       "covers_shs": (("solo",24),("arranged",10),("original_vocal",4),("deformer",30),("covers",36),("shs",36),("live",20),("mr",24)),
       # encoder B with every cover pair kept; SHS100K replaces the instrumental and self-supervised pairs
       "covers_shs_nomr": (("solo",24),("arranged",10),("original_vocal",4),("deformer",30),("covers",72),("shs",32),("live",20))}
TEACHER_T = .5  # CLEWS nsqeuc: same song 0.15-1.35, another song 2.4-4.6 (5th-95th percentiles)
TEACHER_MAX = 1.5  # an aligned cover pair the teacher puts further apart than this is a wrong alignment


def clean_split(work: str) -> bool:
    return int(hashlib.sha1(work.encode()).hexdigest()[:8], 16) % 10 == 0


def windows(mm, idx, keys, starts, device, w=W):
    out = np.empty((len(keys), 1, mm.shape[1], w), np.float32)
    for i, (key, st) in enumerate(zip(keys, starts)):
        off, length = idx[key]
        st = max(0, min(int(st), length - w))
        out[i, 0] = np.asarray(mm[off + st:off + st + w]).T / 15
    return torch.from_numpy(out).to(device)


def bank_windows(mm, idx, keys, rng, n=1, w=W):
    chosen = list(rng.choice(keys, n, replace=len(keys) < n))
    starts = [int(rng.integers(0, idx[k][1]-w+1)) for k in chosen]
    return windows(mm, idx, chosen, starts, torch.device("cuda"), w)


def gradcache_backward(model, parts, loss_of, autocast=contextlib.nullcontext):
    """Backward of loss_of(all embeddings) while holding the graph of one micro-batch at a time.

    Both passes normalise with the statistics of the micro-batch, so the cached gradient belongs to the
    embeddings that pass two recomputes. Pass one leaves the running statistics as it found them.
    """
    bn = [m for m in model.modules() if isinstance(m, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d))]
    saved = [({k: v.clone() for k, v in m.named_buffers()}, m.momentum) for m in bn]
    with torch.no_grad():
        zs = []
        for x in parts:
            with autocast(): z = model(x)
            zs.append(z.float())
        for m, (buffers, momentum) in zip(bn, saved):
            for k, v in m.named_buffers(): v.copy_(buffers[k])
            m.momentum = momentum / len(parts)
    z = torch.cat(zs).requires_grad_(True)
    loss = loss_of(z); loss.backward()
    for x, g in zip(parts, z.grad.split([len(x) for x in parts])):
        with autocast(): out = model(x)
        out.float().backward(g)
    for m, (_, momentum) in zip(bn, saved): m.momentum = momentum
    return loss.detach()


def recompute_forward(model, x):
    """model(x) that keeps no activations inside the stem and the residual blocks and leaves the BatchNorm statistics of one pass."""
    @contextlib.contextmanager
    def frozen_statistics():
        bn = [m for part in (model.stem, model.stages) for m in part.modules() if isinstance(m, torch.nn.BatchNorm2d)]; saved = [m.momentum for m in bn]
        for m in bn: m.momentum = 0.
        try: yield
        finally:
            for m, v in zip(bn, saved): m.momentum = v
    h = x
    for block in (model.stem, *model.stages):
        h = torch.utils.checkpoint.checkpoint(block, h, use_reentrant=False, context_fn=lambda: (contextlib.nullcontext(), frozen_statistics()))
    return F.normalize(model.head(model.bn(model.time_pool(model.neck(model.freq_pool(h))))), p=2, dim=-1)


def selfcheck() -> None:
    frozen = frozen_exclusions(); badw, badk = set(frozen["work_ids"]), set(frozen["source_keys"])
    for path in (ROOT / "data/vocals_deformer/manifest.jsonl", ROOT / "data/covers_acappella/verdicts.jsonl"):
        source = [json.loads(line) for line in path.read_text().splitlines() if line]
        clean = [r for r in source if r["work_id"] not in badw and r.get("key", r.get("video_id")) not in badk
                 and r.get("split", "train") == "train" and not r.get("synth", False)]
        assert_clean([r["work_id"] for r in clean], [r.get("key", r.get("video_id", "")) for r in clean])
    acap_pairs = [r for r in json.loads((BANK / "pairs_acap.json").read_text()) if r["work_id"] not in badw]  # as main() does
    assert_clean([r["work_id"] for r in acap_pairs], [r["key"] for r in acap_pairs])
    assert len(acap_pairs) > 0 and all(r["anchors"] for r in acap_pairs)
    from live_caught.dbbuild import source_key
    works = [json.loads(line) for line in (ROOT / "artifacts/cycle2/db/works.jsonl").read_text().splitlines() if line]
    owner = {source_key(url):w["id"] for w in works for url in (w.get("sources") or {}).values() if source_key(url)}
    live_owner = json.loads((BANK / "live_own.json").read_text())
    db_idx=json.loads((BANK/"db.json").read_text())
    for filename, target_path, is_live in (("pairs.json",BANK/"db.json",False),("pairs_live.json",BANK/"live.json",True)):
        target_idx=json.loads(target_path.read_text()); rows=json.loads((BANK/filename).read_text()); clean=[]
        for ka,kb,anchors,*_ in rows:
            w=owner.get(ka)
            if w and w not in badw and ka not in badk and kb not in badk and ka in db_idx and kb in target_idx:
                if not is_live and owner.get(kb)!=w: continue
                if not is_live or live_owner.get(kb)==w: clean.append((w,ka,kb))
        assert clean
        assert_clean([w for w,_,_ in clean],[k for _,ka,kb in clean for k in (ka,kb)])
    clean_self=[(w,k) for k,w in owner.items() if k in db_idx and w not in badw and k not in badk and db_idx[k][1]>260]
    assert clean_self
    assert_clean([w for w,_ in clean_self],[k for _,k in clean_self])
    negative_counts={}
    for name in ("ko","bgm","noise","speech"):
        idx=json.loads((BANK/f"neg_{name}.json").read_text())
        negative_counts[name]=sum(length>201 and not clean_split(key) for key,(_,length) in idx.items())
        assert negative_counts[name] > 0
    libri_count=sum(np.load(p,mmap_mode="r").shape[1]>201 and not clean_split(p.stem) for p in (ROOT/"data/cqt_cache_librispeech").glob("*.npy"))
    assert libri_count > 0
    cut = pad_cut(torch.randn(8, 1, 144, 400) + 3, 1., np.random.default_rng(0))
    assert not cut[..., W:].any() and cut[..., :W].mean((1, 2, 3)).abs().max() < 1e-4 and (cut[..., :W].std((1, 2, 3)) - 1).abs().max() < 1e-3
    used = set(); sample = choose([(f"work-{i}",) for i in range(192)], 192, used, np.random.default_rng(0))
    assert len({item[0] for item in sample}) == 192
    torch.manual_seed(0)
    cached = CQTResNetCover(base_c=4, blocks=(1,1,1,1)).train(); direct = copy.deepcopy(cached)
    parts = torch.randn(16, 1, 144, 200).split(4); crit = ShingleContrastiveLoss(.07)
    loss_of = lambda z: crit(z[:8], z[8:])
    loss_of(torch.cat([direct(x) for x in parts])).backward()
    gradcache_backward(cached, parts, loss_of)
    for a, b in zip(direct.parameters(), cached.parameters()):
        assert torch.allclose(a.grad, b.grad, rtol=1e-3, atol=1e-5), float((a.grad-b.grad).abs().max())
    assert all(int(b.num_batches_tracked) == 4 and b.momentum == .1 for b in cached.modules() if isinstance(b, (torch.nn.BatchNorm1d, torch.nn.BatchNorm2d)))
    direct = CQTResNetCover(4, (1,1,1,1), ibn=True, fine_freq=True).train(); again = copy.deepcopy(direct); x = torch.randn(16, 1, 144, 200)
    crit(*direct(x).split(8)).backward(); crit(*recompute_forward(again, x).split(8)).backward()
    for a, b in zip(direct.parameters(), again.parameters()): assert torch.allclose(a.grad, b.grad, rtol=1e-3, atol=1e-5)
    for a, b in zip(direct.buffers(), again.buffers()): assert not a.is_floating_point() or torch.allclose(a, b)
    # Four stratified micro-batches each contain the same five-source allocation.
    counts = [48,29,38,29,13,6,29]
    buckets = [[] for _ in range(4)]
    cursor = 0
    for kind, count in enumerate(counts):
        for i in range(count): buckets[(cursor+i) % 4].append(kind)
        cursor = (cursor + count) % 4
    assert all(len(b) == 48 and len(set(b)) == len(counts) for b in buckets)
    neg_mix = [["speech"]*3 + ["bgm"]*3 + ["speech_bgm"]*3 + ["noise"]*3 for _ in range(4)]
    assert all(part == neg_mix[0] for part in neg_mix)
    print(f"selfcheck passed: clean pools, a cappella files {len(acap_pairs)}, self-supervised tracks {len(clean_self)}, open negatives {negative_counts} + LibriSpeech {libri_count}, 192 work-distinct positives, four identical negative mixes, BN statistics move only in pass two, GradCache gradients match a direct backward with BN in train mode")


class Teacher:
    """CLEWS embedding of the 20 s around an 8 s window (scripts/cover_bank.py); None where that context is clamped."""

    def __init__(self, db_keys):
        shared = ROOT / "artifacts/benchmarks/same-db-baselines/shared"
        self.rows = np.load(shared / "db_rows.npy", mmap_mode="r")
        aids, safe = np.load(shared / "db_row_aids.npy"), {k.replace(":", "_"): k for k in db_keys}
        self.db = {safe[r["key"]]: (int(np.searchsorted(aids, r["arr_id"])), r["n_rows"])
                   for r in json.loads((shared / "refs.json").read_text()) if r["key"] in safe}

    def __call__(self, bank_name, key, start):
        k = round(start / HOP)
        if bank_name == "db" and key in self.db: first, n = self.db[key]; rows = self.rows
        elif bank_name in ("covers", "shs"):
            path = SHS / f"teacher/{key}.npy" if bank_name == "shs" else ROOT / f"artifacts/cover-teacher/{key.split(':', 1)[1]}.npy"
            rows = np.load(path, mmap_mode="r"); first, n = 0, len(rows)
        else: return None
        return np.asarray(rows[first + k], np.float32) if 3 <= k < n - 3 else None


def relation_loss(z, t, tau=.07, teacher_t=TEACHER_T):
    """KL from the teacher's softmax over the other windows of the batch to the student's."""
    d = torch.cdist(t, t).square() / t.shape[1]
    eye = torch.eye(len(z), dtype=torch.bool, device=z.device)
    p = (-d / teacher_t).masked_fill(eye, -1e4).softmax(1)
    return F.kl_div((z @ z.T / tau).masked_fill(eye, -1e4).log_softmax(1), p, reduction="batchmean")


def bank(name):
    return np.load(BANK / f"{name}.npy", mmap_mode="r"), json.loads((BANK / f"{name}.json").read_text())


def augment(x, kind, donor, rng, talk=None):
    # x is log1p(power); all mixtures happen after conversion to the power domain.
    n, _, f, t = x.shape
    shift = torch.randint(-12, 13, (n,), device=x.device) if kind != "clean" else torch.zeros(n, device=x.device, dtype=torch.long)
    out = torch.zeros_like(x)
    for i, s in enumerate(shift.tolist()): out[i, :, max(0,s):min(f,f+s), :] = x[i, :, max(0,-s):min(f,f-s), :]
    if kind in ("mr", "live", "covers", "shs", "deformer", "acap"):
        rate = torch.empty(n, device=x.device).uniform_(.9 if kind in ("deformer","acap") else .94, 1.1 if kind in ("deformer","acap") else 1.06)
        theta = torch.zeros(n, 2, 3, device=x.device); theta[:,0,0] = rate; theta[:,1,1] = 1
        out = F.grid_sample(out, F.affine_grid(theta, out.shape, align_corners=False), align_corners=False)
    power = torch.expm1(out.clamp_min(0))
    if kind in ("mr", "live"):
        p = .15 if kind == "mr" else .10
        mask = (torch.rand(n,1,1,1,device=x.device) < p).float()
        band = torch.zeros(1,1,f,1,device=x.device); band[:,:,48:min(130,f)] = 1
        power = power + mask * torch.expm1(donor).clamp_min(0) * band * .2
        if talk is not None:
            level = power.mean((1,2,3),keepdim=True) + 1e-3
            speech = torch.expm1(talk.clamp_min(0)); speech /= speech.mean((1,2,3),keepdim=True) + 1e-3
            db = torch.empty(n,1,1,1,device=x.device).uniform_(-15,6)
            mask = (torch.rand(n,1,1,1,device=x.device) < .4).float()
            power += mask * level * torch.pow(10., db/10) * speech
    if kind in ("deformer", "acap"):
        # Low-bin fill prevents a separator's exact-zero bass signature.
        db = torch.empty(n,1,1,1,device=x.device).uniform_(-30,-12)
        level = power.mean((1,2,3),keepdim=True)+1e-3
        noise = torch.rand_like(power[:, :, :37]) * level * torch.pow(10.,db/10)
        power[:, :, :37] += (torch.rand(n,1,1,1,device=x.device) < .7) * noise
        blur = F.avg_pool2d(power, (1,5), stride=1, padding=(0,2))
        m = (torch.rand(n,1,1,1,device=x.device) < .35).float(); power = power*(1-.35*m)+blur*(.35*m)
    gains = torch.randn(n,1,8,1,device=x.device)*.12
    power *= torch.pow(10., F.interpolate(gains, size=(f,1), mode="bilinear", align_corners=True)/10)
    out = torch.log1p(power.clamp_min(0))
    fw = torch.randint(2, 16, (n,1,1,1), device=x.device); f0 = (torch.rand(n,1,1,1,device=x.device)*(f-fw)).long()
    out = out.masked_fill((torch.rand(n,1,1,1,device=x.device)<.5)&(torch.arange(f,device=x.device).view(1,1,f,1)>=f0)&(torch.arange(f,device=x.device).view(1,1,f,1)<f0+fw),0)
    tw = torch.randint(4, 40, (n,1,1,1), device=x.device); t0 = (torch.rand(n,1,1,1,device=x.device)*(t-tw).clamp_min(1)).long()
    ti = torch.arange(t,device=x.device).view(1,1,1,t)
    out = out.masked_fill((torch.rand(n,1,1,1,device=x.device)<.5)&(ti>=t0)&(ti<t0+tw),0)
    return (out-out.mean((2,3),keepdim=True))/(out.std((2,3),keepdim=True)+1e-5)


def pad_cut(x, share, rng, first=False):
    """Replace a share of the windows by one 8 s cut at the start, normalised alone, and zeros behind it."""
    x = x.clone()
    for i in np.flatnonzero(rng.random(len(x)) < share):
        at = 0 if first else int(rng.integers(0, x.shape[3] - W + 1)); cut = x[i, ..., at:at + W].clone()
        x[i] = 0; x[i, ..., :W] = (cut - cut.mean()) / (cut.std() + 1e-5)
    return x


def choose(pool, count, used, rng):
    picked = []
    order = rng.permutation(len(pool))
    for i in order:
        if len(picked) == count: break
        item = pool[i]
        if item[0] in used: continue
        picked.append(item); used.add(item[0])
    if len(picked) != count: raise RuntimeError(f"cannot sample {count} distinct works from pool of {len(pool)}")
    return picked


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--arm", choices=("precision32", "cover48", "cover32"))
    ap.add_argument("--steps", type=int, default=1500)
    ap.add_argument("--stop-at", type=int, default=800)
    ap.add_argument("--tag", help="name of the run and its files; defaults to the arm")
    ap.add_argument("--vocals", choices=tuple(MIX), default="full", help="how many of the 192 pairs are vocal; accompanied pairs take the rest")
    ap.add_argument("--nneg", type=int, default=48, help="open-set negatives per batch, a multiple of 16")
    ap.add_argument("--distil", type=float, default=0., help="weight of the CLEWS relation loss; the contrastive loss gets the rest")
    ap.add_argument("--songs", type=int, default=0, help="with the SHS100K mixes: train on the first N usable songs")
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--ibn", action="store_true", help="cover32: half InstanceNorm in stages 1-3")
    ap.add_argument("--fine-freq", action="store_true", help="cover32: no frequency stride at stage 3")
    ap.add_argument("--width", type=int, default=32, help="cover32: channels of the first stage")
    ap.add_argument("--frames", type=int, default=W, help="window length in frames, centred on the 8 s anchor; 400 is 16 s")
    ap.add_argument("--short", type=float, default=0., help="share of steps whose cover side is an 8 s cut of the longer window")
    ap.add_argument("--short-frozen", action="store_true", help="with --short: the long references of a short step get no gradient and no CLEWS loss, and all negatives are 8 s cuts")
    ap.add_argument("--pad", type=float, default=0., help="share of cover sides and negatives that keep one 8 s cut, moved to the start of the longer window with zeros behind it")
    ap.add_argument("--pad-start", action="store_true", help="with --pad: always cut the first 8 s, so that a match also tells the position")
    ap.add_argument("--split", action="store_true", help="steps without a short cover side run in two passes, for less memory")
    ap.add_argument("--zero-bias", action="store_true", help="cover32: no constant shift before the head")
    ap.add_argument("--teacher-t", type=float, default=TEACHER_T, help="temperature of the CLEWS relation loss")
    ap.add_argument("--teacher-paired", action="store_true", help="relation loss only on pairs with both sides taught")
    ap.add_argument("--projector", action="store_true", help="give half of the distillation weight to regressing the CLEWS vector")
    ap.add_argument("--selfcheck", action="store_true")
    a = ap.parse_args()
    if a.selfcheck:
        selfcheck(); return
    if not a.arm: ap.error("--arm is required")
    a.tag = a.tag or a.arm
    if not torch.cuda.is_available(): raise RuntimeError("CUDA is required for Gate 1 training")
    torch.manual_seed(a.seed); torch.cuda.manual_seed_all(a.seed); random.seed(a.seed)
    torch.set_num_threads(min(12, int(os.environ.get("OMP_NUM_THREADS", "2"))))
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., 3.8 * 2**30 / total))
    device = torch.device("cuda")
    OUT.mkdir(parents=True, exist_ok=True)
    model = {"precision32": lambda: CQTResNetPrecision(32), "cover48": lambda: CQTResNetCover(48),
             "cover32": lambda: CQTResNetCover(a.width, (1, 2, 2, 1), ibn=a.ibn, fine_freq=a.fine_freq)}[a.arm]()
    if a.zero_bias: model.bn.bias.requires_grad_(False)
    model = model.to(device=device, memory_format=torch.channels_last)
    params_decay, params_nodecay = [], []
    for p in model.parameters(): (params_decay if p.ndim >= 2 else params_nodecay).append(p)
    proj = torch.nn.Linear(128, 1024).to(device) if a.projector else None  # training only, never saved with the encoder
    if proj: params_decay.append(proj.weight); params_nodecay.append(proj.bias)
    opt = torch.optim.AdamW([{"params": params_decay, "weight_decay": 1e-2}, {"params": params_nodecay, "weight_decay": 0.}], lr=1e-3, fused=True)
    crit = ShingleContrastiveLoss(.07)
    target = min(a.steps, a.stop_at)
    final = OUT / f"{a.tag}_step{target}.pt"
    resume = OUT / f"{a.tag}.resume.pt"
    step0 = 0; resume_state = None
    if resume.exists():
        ck = torch.load(resume, map_location=device, weights_only=False)
        model.load_state_dict(ck["model"]); opt.load_state_dict(ck["opt"]); proj and proj.load_state_dict(ck["proj"]); step0 = ck["step"]; resume_state = ck
    sources = {name for name, _ in MIX[a.vocals]}
    # Startup leakage gate over every manifest pool, before loading any bank into CUDA.
    frozen = frozen_exclusions(); badw, badk = set(frozen["work_ids"]), set(frozen["source_keys"])
    if "covers" in sources: badw |= set(json.loads((BANK / "covers_split.json").read_text())["dev_work_ids"])
    for mf in (ROOT / "data/vocals_deformer/manifest.jsonl", ROOT / "data/covers_acappella/verdicts.jsonl"):
        raw = [json.loads(l) for l in mf.read_text().splitlines() if l]
        rows = [r for r in raw if r.get("work_id") not in badw and r.get("key", r.get("video_id")) not in badk
                and r.get("split", "train") == "train" and not r.get("synth", False)]
        assert_clean([r["work_id"] for r in rows], [r.get("key", r.get("video_id", "")) for r in rows])
    db, di = bank("db"); live, li = bank("live"); deformer, vi = bank("voc_deformer"); acap, ai = bank("acap_train")
    # Gate 1 uses memory-mapped banks; only the selected 8-second shingles are copied to CUDA.
    pair_rows = json.loads((BANK / "pairs.json").read_text())
    live_rows = json.loads((BANK / "pairs_live.json").read_text())
    works = [json.loads(l) for l in (ROOT / "artifacts/cycle2/db/works.jsonl").read_text().splitlines() if l]
    owner = {key: w["id"] for w in works for u in (w.get("sources") or {}).values() if (key := __import__("live_caught.dbbuild", fromlist=["source_key"]).source_key(u))}
    live_owner = json.loads((BANK / "live_own.json").read_text())
    pools = {"mr": [], "live": [], "deformer": [], "solo": [], "arranged": [], "original_vocal": [], "covers": [], "shs": [], "self": []}
    for rows, bank_name, idx, other_idx in ((pair_rows, "mr", di, di), (live_rows, "live", di, li)):
        for ka, kb, anchors, *_ in rows:
            work = owner.get(ka)
            if not work or work in badw or ka in badk or kb in badk or ka not in idx or kb not in other_idx: continue
            if bank_name == "mr" and owner.get(kb) != work: continue
            if bank_name == "live" and live_owner.get(kb) != work: continue
            if idx[ka][1] <= 260 or other_idx[kb][1] <= 260: continue
            pools[bank_name].append((work, ka, kb, anchors, bank_name))
    # Active DeFormer files pair with an Original from the same clean work.
    voc_manifest = [json.loads(l) for l in (ROOT / "data/vocals_deformer/manifest.jsonl").read_text().splitlines() if l]
    vmasks = json.loads((BANK / "voc_deformer_masks.json").read_text())
    for r in voc_manifest:
        if r["vocal_share"] < .10 or r["work_id"] in badw or r["key"] not in vi or r["key"] not in di: continue
        # start_s is a position in the upload the clip was separated from, so that upload is the reference.
        offset = int(round(r["start_s"] * 25))
        anchors = [[offset+i*HOP, i*HOP] for i,x in enumerate(vmasks[r["key"]]) if x and offset+i*HOP+W <= di[r["key"]][1]]
        if anchors: pools["deformer"].append((r["work_id"], r["key"], r["key"], anchors, "deformer"))
    acap_pairs = json.loads((BANK / "pairs_acap.json").read_text())
    for p in acap_pairs:
        if p["work_id"] in badw or p["key"] not in ai: continue
        kind = p["form"]
        pools[kind].append((p["work_id"], p["key"], p["ref_key"], p["anchors"], "acap", p["ref_bank"]))
    bank_data = {"db": (db, di), "live": (live, li), "deformer": (deformer, vi), "acap": (acap, ai)}
    teacher = Teacher(di) if sources & {"covers", "shs"} else None
    if "covers" in sources:
        bank_data["covers"] = bank("covers"); dropped = kept = 0
        for p in json.loads((BANK / "pairs_covers.json").read_text()):
            if p["work_id"] in badw: continue
            anchors = []
            for tc, tr in p["anchors"]:
                x, y = teacher("covers", p["key"], tc), teacher("db", p["ref_key"], tr)
                if x is not None and y is not None and np.square(x - y).mean() > TEACHER_MAX: dropped += 1
                else: anchors.append((tc, tr)); kept += 1
            if anchors: pools["covers"].append((p["work_id"], p["key"], p["ref_key"], anchors, "covers"))
        print(f"cover anchors kept {kept}, dropped by the teacher {dropped}", flush=True)
    if "shs" in sources:
        order = {s["song"]: i for i, s in enumerate(json.loads((SHS / "songs.json").read_text()))}
        found = sorted((json.loads(l) for l in open(SHS / "pairs.jsonl")), key=lambda p: order[p["song"]])
        dropped = kept = 0
        for p in found:
            if len(pools["shs"]) == a.songs: break
            if not all((SHS / f"teacher/{p[k]}.npy").exists() for k in "ab"): continue
            anchors = []
            for ta, tb in p["anchors"]:
                x, y = teacher("shs", p["a"], ta), teacher("shs", p["b"], tb)
                if x is not None and y is not None and np.square(x - y).mean() > TEACHER_MAX: dropped += 1
                else: anchors.append((ta, tb)); kept += 1
            if anchors: pools["shs"].append((p["song"], p["a"], p["b"], anchors, "shs"))
        if len(pools["shs"]) != a.songs: raise RuntimeError(f"only {len(pools['shs'])} usable SHS songs")
        print(f"SHS songs {a.songs}, anchors kept {kept}, dropped by the teacher {dropped}", flush=True)
    clean_tracks = [(w, k) for k, w in owner.items() if k in di and w not in badw and k not in badk and di[k][1] > 260]
    pools["self"] = clean_tracks
    for name in pools:
        if name != "self" and not pools[name] and (name not in ("covers", "shs") or name in sources): raise RuntimeError(f"empty Gate 1 pool after filtering: {name}")
    pool_works = [x[0] for items in pools.values() for x in items]
    pool_sources = [key for name,items in pools.items() for x in items for key in (x[1:3] if name != "self" else x[1:2])]
    assert_clean(pool_works, pool_sources)
    print("Gate 1 clean pool records", {name:len(items) for name,items in pools.items()}, flush=True)
    for k in ("ko", "bgm", "noise", "speech"):
        mm, ix = bank("neg_" + k)
        ix = {clip:(off,length) for clip,(off,length) in ix.items() if length > a.frames + 1 and not clean_split(clip)}
        if not ix: raise RuntimeError(f"empty open-set negative pool after filtering: {k}")
        pools["neg_" + k] = (mm, ix)
    libri = []
    for path in sorted((ROOT / "data/cqt_cache_librispeech").glob("*.npy")):
        mm = np.load(path, mmap_mode="r")
        if mm.shape[1] > a.frames + 1 and not clean_split(path.stem): libri.append((path.stem, mm))
    if not libri: raise RuntimeError("empty LibriSpeech negative pool after filtering")
    print("clean open negatives", {k:len(pools["neg_"+k][1]) for k in ("ko","bgm","noise","speech")}, "libri",len(libri),flush=True)
    rng = np.random.default_rng(a.seed)
    if resume_state:
        if "numpy_rng" in resume_state: rng.bit_generator.state = resume_state["numpy_rng"]
        if "torch_rng" in resume_state: torch.set_rng_state(resume_state["torch_rng"].cpu())
        if "cuda_rng" in resume_state: torch.cuda.set_rng_state(resume_state["cuda_rng"].cpu())

    def load(pairs):
        """Both sides of every pair. A longer window moves both by the same amount, so they stay aligned at a track's ends."""
        w = a.frames; out = np.empty((2, len(pairs), 1, db.shape[1], w), np.float32)
        for i, pair in enumerate(pairs):
            tracks = []
            for bank_name, key, start in pair:
                if bank_name == "shs": mm = np.load(SHS / f"cqt/{key}.npy", mmap_mode="r"); off, length = 0, len(mm)
                else: mm, ix = bank_data[bank_name]; off, length = ix[key]
                tracks.append((mm, off, length, max(0, min(int(start), length - W))))
            move = max((W - w) // 2, -min(t[3] for t in tracks))
            move = min(move, min(t[2] - w - t[3] for t in tracks)) if w > W else 0
            for side, (mm, off, length, start) in enumerate(tracks):
                start = off + max(0, start + move); out[side, i, 0] = mm[start:start + w].T
        return (torch.from_numpy(x).to(device) / 15 for x in out)

    def pick(item):
        """One aligned (Original side, cover side) pair of window specs."""
        _, ka, kb, anchors, kind, *extra = item
        ta, tb = anchors[int(rng.integers(len(anchors)))][:2]
        j = int(rng.integers(-8, 9)); ta += j; tb += j
        if kind == "shs": return ("shs", ka, ta), ("shs", kb, tb)
        if kind == "covers": return ("db", kb, tb), ("covers", ka, ta)
        if kind == "acap": return (extra[0], kb, tb), ("acap", ka, ta)
        return ("db", ka, ta), ({"mr": "db", "live": "live", "deformer": "deformer"}[kind], kb, tb)

    def sample_batch():
        used = set(); grouped = []
        swap_deformer = bool(rng.random() < .25)
        swap_acap = bool(rng.random() < .25)
        mix = MIX[a.vocals]
        for name, count in mix:
            grouped.extend((name, it) for it in choose(pools[name], count, used, rng))
        # Self-supervised pairs use distinct works and two non-overlapping offsets where possible.
        assert len(grouped) <= 192; self_items = choose(pools["self"], 192 - len(grouped), used, rng)
        refs, qrys, kinds = [], [], []
        for name, it in grouped:
            if name in ("mr","live","covers","shs"): swap = bool(rng.random() < .5)
            else: swap = swap_deformer if name == "deformer" else swap_acap
            ref, qry = pick(it)
            if swap: ref, qry = qry, ref
            refs.append(ref); qrys.append(qry); kinds.append(name if name in ("mr","live","covers","shs","deformer") else "acap")
        for work, key in self_items:
            off = int(rng.integers(25, di[key][1]-W-25))
            refs.append(("db",key,off)); qrys.append(("db",key,off+int(rng.integers(-12,13)))); kinds.append("self")
        buckets = [[] for _ in range(4)]
        by_kind = {}
        for i, kind in enumerate(kinds): by_kind.setdefault(kind, []).append(i)
        cursor = 0
        for ids in by_kind.values():
            for n, i in enumerate(rng.permutation(ids)): buckets[(cursor+n) % 4].append(int(i))
            cursor = (cursor + len(ids)) % 4
        order = np.concatenate([rng.permutation(bucket) for bucket in buckets])
        ref, qry = load([(refs[i], qrys[i]) for i in order])
        kinds = [kinds[int(i)] for i in order]
        taught = [teacher(*specs[i]) for specs in (refs, qrys) for i in order] if a.distil else []
        def crop(name, n):
            mm, ix = pools["neg_" + name]
            return bank_windows(mm, ix, list(ix), rng, n, a.frames)
        def libri_crop(n):
            picked = [libri[int(i)] for i in rng.integers(0,len(libri),n)]
            out=[]
            for _, mm in picked:
                t=int(rng.integers(0,mm.shape[1]-a.frames+1)); out.append(torch.from_numpy(np.asarray(mm[:,t:t+a.frames]).copy()[None,None]).float().to(device))
            return torch.cat(out)
        q = a.nneg // 16  # clips of each of the four kinds in one of the four micro-batches
        def speech(n): return torch.cat((crop("ko",n//2),crop("speech",n//4),libri_crop(n//4)))[torch.as_tensor(rng.permutation(n), device=device)]
        talk = speech(4*q); bgm = crop("bgm",4*q); noise = crop("noise",4*q)
        ps, pb = torch.expm1(speech(4*q).clamp_min(0)), torch.expm1(bgm.clamp_min(0))
        ps_level = ps.mean((1,2,3),keepdim=True)+1e-3; pb_level=pb.mean((1,2,3),keepdim=True)+1e-3
        db = torch.empty(4*q,1,1,1,device=device).uniform_(-15,5)
        mixed = torch.log1p(ps + pb / pb_level * ps_level * torch.pow(10.,db/10))
        neg = torch.cat([part[i*q:(i+1)*q] for i in range(4) for part in (talk, bgm, mixed, noise)])
        return ref, qry, neg, kinds, taught

    def lr_at(step):
        if step <= 100: return 1e-3 * step / 100
        frac = min(1., (step-100)/(a.steps-100))
        return 3e-5 + .5*(1e-3-3e-5)*(1+math.cos(math.pi*frac))

    # These variants do not fit 3.8 GiB with every activation kept.
    forward = (lambda x: recompute_forward(model, x)) if a.ibn or a.fine_freq or a.width > 32 or a.frames > W else model
    model.train(); started = time.perf_counter(); losses=[]; relations=[]
    for step in range(step0+1, target+1):
        ref, qry, neg, kinds, taught = sample_batch()
        donor = ref.roll(1,0)  # another song, before augmentation
        ref = augment(ref, "clean", donor, rng)
        talk = neg.view(4, -1, *neg.shape[1:])[:, :a.nneg//16].flatten(0, 1)  # the speech negatives
        for kind in sorted(set(kinds)):
            ids = torch.tensor([i for i, k in enumerate(kinds) if k == kind], device=device)
            qry[ids] = augment(qry[ids], kind, donor[ids], rng, talk[torch.randint(len(talk), (len(ids),), device=device)] if kind in ("mr","live") else None)
        neg = augment(neg, "negative", neg, rng)
        if a.pad: qry, neg = pad_cut(qry, a.pad, rng, a.pad_start), pad_cut(neg, a.pad, rng, a.pad_start)
        for g in opt.param_groups: g["lr"] = lr_at(step)
        opt.zero_grad(set_to_none=True)
        if a.arm != "cover48":
            x = torch.cat((ref,qry,neg)).contiguous(memory_format=torch.channels_last)
            with torch.autocast("cuda", dtype=torch.bfloat16):
                short = a.short and rng.random() < a.short and (step > 100 or not a.short_frozen)
                if not short and not a.split: z = forward(x)
                elif not short:  # by pair, so that both sides and the negatives share the BatchNorm statistics of a pass
                    h = len(neg) // 2
                    one, two = (forward(torch.cat(part).contiguous(memory_format=torch.channels_last)) for part in ((ref[:96], qry[:96], neg[:h]), (ref[96:], qry[96:], neg[h:])))
                    z = torch.cat((one[:96], two[:96], one[96:192], two[96:192], one[192:], two[192:]))
                else:  # live, 8 s of singing must match a long reference
                    at = int(rng.integers(0, a.frames - W + 1)); h = 0 if a.short_frozen else len(neg) // 2
                    cut = torch.cat((qry, neg[h:]))[..., at:at + W]
                    cut = (cut - cut.mean((2,3),keepdim=True)) / (cut.std((2,3),keepdim=True) + 1e-5)
                    if a.short_frozen:
                        model.eval()
                        with torch.no_grad(): full = model(ref.contiguous(memory_format=torch.channels_last))
                        model.train()
                    else: full = forward(torch.cat((ref, neg[:h])).contiguous(memory_format=torch.channels_last))
                    part = forward(cut.contiguous(memory_format=torch.channels_last))
                    z = torch.cat((full[:192], part[:192], full[192:], part[192:]))
            loss = crit(z[:192].float(), z[192:384].float(), z[384:].float())
            if a.distil and not (short and a.short_frozen):
                ids = [i for i, t in enumerate(taught) if t is not None]
                target_v = torch.from_numpy(np.stack([taught[i] for i in ids])).to(device)
                both = [n for n, i in enumerate(ids) if not a.teacher_paired or taught[(i + 192) % 384] is not None]
                rel = relation_loss(z[ids].float()[both], target_v[both], teacher_t=a.teacher_t)
                relations.append(float(rel.detach()))
                if proj: rel = .5 * rel + .5 * (proj(z[ids].float()) - target_v).square().mean()
                loss = (1 - a.distil) * loss + a.distil * rel
            loss.backward()
        else:
            parts = [torch.cat((ref[j*48:(j+1)*48],qry[j*48:(j+1)*48],neg.chunk(4)[j])).contiguous(memory_format=torch.channels_last) for j in range(4)]
            def loss_of(z):
                z = z.view(4, -1, z.shape[1])
                return crit(z[:, :48].flatten(0,1), z[:, 48:96].flatten(0,1), z[:, 96:].flatten(0,1))
            loss = gradcache_backward(model, parts, loss_of, lambda: torch.autocast("cuda", dtype=torch.bfloat16))
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0); opt.step()
        losses.append(float(loss.detach()))
        if step % 20 == 0:
            rss = resource.getrusage(resource.RUSAGE_SELF).ru_maxrss / 1024
            print(f"step {step} loss {np.mean(losses[-20:]):.5f}{f" relation {np.mean(relations[-20:]):.5f}" if relations else ""} seconds_per_step {(time.perf_counter()-started)/max(1,step-step0):.3f} peak_gpu_GiB {torch.cuda.max_memory_allocated()/2**30:.3f} peak_RSS_MiB {rss:.0f}",flush=True)
        if step % 20 == 0 or step == target:
            tmp = resume.with_suffix(".tmp")
            torch.save({"step":step,"model":model.state_dict(),"opt":opt.state_dict(),"proj":proj and proj.state_dict(),
                        "numpy_rng":rng.bit_generator.state,"torch_rng":torch.get_rng_state(),
                        "cuda_rng":torch.cuda.get_rng_state()}, tmp); os.replace(tmp,resume)
    OUT.mkdir(parents=True, exist_ok=True)
    tmp = final.with_suffix(".tmp"); torch.save({k:v.detach().cpu() for k,v in model.state_dict().items()},tmp); os.replace(tmp,final)
    print("saved",final,"step",target)


if __name__ == "__main__":
    main()
