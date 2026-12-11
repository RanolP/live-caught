"""Singing-vs-not-singing head over the frozen CQT-ResNet-P embedding.

Input kind: pre-head pooled feature (N, 384), i.e. the input of
``CQTResNetPrecision.head``. ``encode_with_singing`` obtains it together with the
128-d embedding from ONE forward pass via a forward-pre-hook on ``model.head``.
"""
from __future__ import annotations

from pathlib import Path

import numpy as np
import torch
import torch.nn as nn

DEFAULT_CKPT = Path(__file__).resolve().parents[2] / "artifacts/singing_head/singing_head_v1.pt"


def build_head(kind: str, in_dim: int, hidden: int = 64) -> nn.Module:
    if kind == "logistic":
        return nn.Linear(in_dim, 1)
    return nn.Sequential(nn.Linear(in_dim, hidden), nn.ReLU(), nn.Dropout(0.1), nn.Linear(hidden, 1))


class SingingHead:
    def __init__(self, path: Path | str = DEFAULT_CKPT) -> None:
        ck = torch.load(path, map_location="cpu", weights_only=False)
        self.kind = ck["kind"]
        self.in_dim = ck["in_dim"]
        self.net = build_head(self.kind, self.in_dim, ck.get("hidden", 64))
        self.net.load_state_dict(ck["state_dict"])
        self.net.eval()
        self.meta = ck.get("meta", {})

    @torch.no_grad()
    def __call__(self, embeddings: np.ndarray) -> np.ndarray:
        x = torch.from_numpy(np.asarray(embeddings, dtype=np.float32).reshape(-1, self.in_dim))
        return torch.sigmoid(self.net(x)).squeeze(-1).numpy()


_cache: dict[str, SingingHead] = {}


def load_singing_head(path: Path | str = DEFAULT_CKPT) -> SingingHead:
    k = str(path)
    if k not in _cache:
        _cache[k] = SingingHead(path)
    return _cache[k]


def singing_prob_from_features(feat384: np.ndarray, path: Path | str = DEFAULT_CKPT) -> np.ndarray:
    """P(singing) from pre-head pooled features, shape (N, 384) -> (N,)."""
    return load_singing_head(path)(feat384)


singing_prob = singing_prob_from_features


def smooth_singing(p: np.ndarray, bias: float, penalty: float) -> np.ndarray:
    """Per-step singing state: two-state Viterbi over logit(p) - bias, where each change of state costs `penalty`.

    The evidence is clipped to +-6 so one very sure step cannot pay for a switch of penalty 10 alone."""
    p = np.asarray(p, dtype=np.float64)
    e = np.clip(np.log(np.clip(p, 1e-9, 1) / np.clip(1 - p, 1e-7, 1)) - bias, -6, 6)
    score, back = np.zeros(2), np.zeros((len(e), 2), bool)
    for i, x in enumerate(e):
        other = score.max() - penalty
        back[i] = np.where(score >= other, [0, 1], score.argmax())
        score = np.maximum(score, other) + [-x / 2, x / 2]
    out, state = np.zeros(len(e), bool), int(score.argmax())
    for i in range(len(e) - 1, -1, -1):
        out[i] = state
        state = int(back[i, state])
    return out


@torch.no_grad()
def encode_with_singing(model: nn.Module, cqt_windows, normalize: bool = True, path: Path | str = DEFAULT_CKPT,
                        bf16: bool = True) -> tuple[np.ndarray, np.ndarray]:
    """One forward pass -> (emb128 (N,128) L2-normed, p_sing (N,)).

    cqt_windows: (N, F, T) log-CQT shingles (T=200). With normalize=True each window gets
    per-shingle mean/std CMVN (std+1e-4) as the tracker does; pass False if already normalised.
    """
    x = torch.as_tensor(np.asarray(cqt_windows), dtype=torch.float32)
    if normalize:
        x = (x - x.mean(dim=(1, 2), keepdim=True)) / (x.std(dim=(1, 2), keepdim=True, unbiased=False) + 1e-4)
    dev = next(model.parameters()).device
    x = x.unsqueeze(1).to(dev)
    cap: list[torch.Tensor] = []
    hk = model.head.register_forward_pre_hook(lambda _m, inp: cap.append(inp[0].detach()))
    try:
        with torch.autocast(device_type=dev.type, dtype=torch.bfloat16, enabled=bf16 and dev.type == "cuda"):
            z = model(x)
    finally:
        hk.remove()
    emb = z.float().cpu().numpy()
    return emb, load_singing_head(path)(cap[0].float().cpu().numpy())
