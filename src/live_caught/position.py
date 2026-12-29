"""Which of several places in a known song is being sung: the stream's band levels against the original's.

Repeated passages share melody and chords, so Stage 2 cannot tell them apart; how each band rises and falls differs.
Both sides come from the log-CQT the encoder already uses.  Every tensor stays on the device of its input, and one
FFT scores all windows of a batch at every lag.
"""

from __future__ import annotations

import numpy as np
import torch
import torch.nn.functional as F

FPS = 12.5
BANDS = 12


@torch.no_grad()
def level_rows(cqt: torch.Tensor) -> torch.Tensor:
    """(..., 144, T) log-CQT at 25 fps -> (..., ceil(T / 2), 12) level against its own 1 s mean, per half octave."""
    y = cqt.float().unflatten(-2, (BANDS, -1)).mean(-2)
    lead = y.shape[:-1]
    y = F.pad(y.reshape(-1, 1, y.shape[-1]), (1, 1), mode="replicate")
    y = F.conv1d(y, y.new_tensor([[[0.25, 0.5, 0.25]]]), stride=2)
    return (y - F.avg_pool1d(y, 13, 1, 6, count_include_pad=False)).reshape(*lead, -1).mT


def _z(x: torch.Tensor, mask: torch.Tensor) -> torch.Tensor:
    n = mask.sum(1, keepdim=True).clamp_min(1)
    x = (x - (x * mask).sum(1, keepdim=True) / n) * mask
    return x / ((x * x).sum(1, keepdim=True) / n).sqrt().clamp_min(1e-6)


@torch.no_grad()
def quantize_rows(x: torch.Tensor) -> torch.Tensor:
    """Rows of a whole recording -> uint8 in 0..3 (2 bits when packed: 9 KB for 4 minutes)."""
    return ((_z(x[None], torch.ones_like(x[None, :, :1]))[0] + 2).floor().clamp(0, 3)).to(torch.uint8)


def pack_rows(rows: np.ndarray) -> np.ndarray:
    """(T, 12) in 0..3 -> (T, 3) bytes, band 0 in the lowest two bits."""
    return (rows.reshape(len(rows), 3, 4) << np.array([0, 2, 4, 6], np.uint8)).sum(2).astype(np.uint8)


def unpack_rows(packed: np.ndarray) -> np.ndarray:
    return ((packed[:, :, None] >> np.array([0, 2, 4, 6], np.uint8)) & 3).reshape(len(packed), BANDS)


@torch.no_grad()
def position_scores(q: torch.Tensor, q_len: torch.Tensor, ref: torch.Tensor, lag: torch.Tensor,
                    radius: int = 12, min_overlap: int = 100) -> torch.Tensor:
    """q (W, Tq, B) level rows zero-padded after q_len; ref (Tr, B); lag (W, N) = reference frame of each window's
    first frame.  -> (W, N) best normalised correlation within `radius` frames; -1 where the overlap is too short."""
    W, Tq, _ = q.shape
    Tr = len(ref)
    n = 1 << (Tq + Tr).bit_length()
    mq = (torch.arange(Tq, device=q.device)[None] < q_len[:, None]).float()[..., None]
    mr = torch.ones(1, Tr, 1, device=q.device)
    q, r = _z(q.float(), mq), _z(ref.float()[None], mr)

    def xc(a, b):
        return torch.fft.irfft((torch.fft.rfft(a, n, 1).conj() * torch.fft.rfft(b, n, 1)).sum(2), n, 1)

    e = xc((q * q).sum(2, keepdim=True), mr) * xc(mq, (r * r).sum(2, keepdim=True))
    s = xc(q, r) / e.clamp_min(1e-3).sqrt()
    s = torch.where(xc(mq, mr) > min_overlap - 0.5, s, -1.0)
    at = lag[..., None] + torch.arange(-radius, radius + 1, device=q.device)
    ok = (at > -Tq) & (at < Tr)
    return torch.where(ok, s.gather(1, (at % n).reshape(W, -1)).reshape(at.shape), -1.0).amax(-1)
