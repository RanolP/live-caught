"""Gate 0: peak GPU memory and step time of CQTResNetCover(48) on the Stage 2 batch of docs/encoder-training-plan.md.

Random input, 20 GradCache steps: embed everything without a graph, take the loss gradient at the embeddings, then
re-encode micro-batches with a graph and push that gradient through. BatchNorm therefore sees micro-batches only.
"""

import argparse
import time

import torch

from live_caught.models import CQTResNetCover
from live_caught.train import ShingleContrastiveLoss

ap = argparse.ArgumentParser()
ap.add_argument("--micro", type=int, default=128)
ap.add_argument("--steps", type=int, default=20)
a = ap.parse_args()
PAIRS, NEG = (32 * 2 * 6 + 64 * 2 + 64 * 2) // 2, 48  # unaligned cliques + aligned pairs + unaccompanied pairs
torch.cuda.set_per_process_memory_fraction(3.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory)
torch.manual_seed(0)
net = CQTResNetCover(48).cuda().train()
opt = torch.optim.AdamW(net.parameters(), 3e-4, weight_decay=1e-2)
loss_fn = ShingleContrastiveLoss()
bank = torch.randint(0, 255, (2 * PAIRS + NEG, 1, 144, 200), dtype=torch.uint8)


def enc(x):
    x = x.cuda().float()
    x = (x - x.mean((2, 3), keepdim=True)) / x.std((2, 3), keepdim=True)
    with torch.autocast("cuda", torch.bfloat16):
        return net(x)


for step in range(a.steps):
    if step == 2:
        torch.cuda.synchronize()
        t0 = time.perf_counter()
    parts = bank.split(a.micro)
    with torch.no_grad():
        z = torch.cat([enc(p) for p in parts]).float()
    z.requires_grad_()
    loss = loss_fn(z[:PAIRS], z[PAIRS : 2 * PAIRS], z[2 * PAIRS :])
    loss.backward()
    opt.zero_grad(set_to_none=True)
    for p, g in zip(parts, z.grad.split(a.micro)):
        enc(p).float().backward(g)
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
    opt.step()
torch.cuda.synchronize()
assert torch.isfinite(loss) and all(torch.isfinite(p).all() for p in net.parameters())
print(f"batch {len(bank)} micro {a.micro} loss {loss.item():.3f} | {(time.perf_counter() - t0) / (a.steps - 2):.2f} s/step | "
      f"peak allocated {torch.cuda.max_memory_allocated() / 2**30:.2f} GiB, reserved {torch.cuda.max_memory_reserved() / 2**30:.2f} GiB")
