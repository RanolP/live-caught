"""Finds the frame where a song's backing track starts, inside a 60 s log-CQT window that ends in the song.

Trained by scripts/train_start_net.py on synthetic streams (talk, waiting music and earlier songs before a catalog song),
so its boundaries are exact and no hand-labelled stream is used."""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

FPS = 25
T = 1500  # window, frames
AFTER = 250  # frames of the window that lie after the anchor


class Residual(nn.Module):
    def __init__(self, c: int, d: int) -> None:
        super().__init__()
        self.f = nn.Sequential(nn.Conv1d(c, c, 5, padding=2 * d, dilation=d, groups=c), nn.Conv1d(c, 2 * c, 1), nn.GroupNorm(8, 2 * c),
                               nn.GELU(), nn.Dropout(0.1), nn.Conv1d(2 * c, c, 1))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return x + self.f(x)


class StartNet(nn.Module):
    def __init__(self, c: int = 128) -> None:
        super().__init__()
        conv = lambda i, o: [nn.Conv2d(i, o, (5, 3), stride=(3, 1), padding=(2, 1)), nn.GroupNorm(8, o), nn.GELU()]  # noqa: E731
        self.front = nn.Sequential(*conv(1, 16), *conv(16, 32), *conv(32, 48))
        self.proj = nn.Conv1d(48 * 6, c, 1)
        self.body = nn.Sequential(*[Residual(c, d) for _ in range(2) for d in (1, 2, 4, 8, 16, 32, 64, 128)])
        self.frame = nn.Conv1d(c, 1, 1)
        self.none = nn.Linear(c, 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        """(N, 144, T) log-CQT -> (N, T + 1) logits: one per start frame, the last one for "no start in this window"."""
        h = self.front(x[:, None] / 3)
        h = self.body(self.proj(h.flatten(1, 2)))
        return torch.cat([self.frame(h)[:, 0], self.none(h.mean(2))], 1)


def load_start_nets(path: Path | str) -> list[StartNet]:
    """The nets of a weight file: one state dict, or a list of them whose probabilities are averaged."""
    w = torch.load(path, map_location="cpu", weights_only=True)
    nets = []
    for sd in w if isinstance(w, list) else [w]:
        nets.append(StartNet())
        nets[-1].load_state_dict(sd)
    return [n.eval() for n in nets]


@torch.no_grad()
def start_probs(net: StartNet, cqt: np.ndarray, anchor: int) -> tuple[int, np.ndarray]:
    """(first frame of the window, T + 1 probabilities) for the song playing at frame `anchor` of cqt (144, frames)."""
    lo = anchor + AFTER - T
    a, b = max(0, lo), min(cqt.shape[1], lo + T)
    x = np.zeros((1, cqt.shape[0], T), np.float32)
    x[0, :, a - lo:b - lo] = cqt[:, a:b]
    return lo, net(torch.from_numpy(x)).softmax(1)[0].numpy()
