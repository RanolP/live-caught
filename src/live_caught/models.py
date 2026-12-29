"""Candidate lightweight CPU-first neural encoders for short-clip song detection.

All models take log-frequency (pseudo-CQT) spectrograms of shape (B, 1, F, T)
and output L2-normalized embeddings of shape (B, embed_dim).

Design principles:
- Strictly frequency-translation equivariant early 2D convs (no freq positional
  encoding) + GeM pooling over frequency -> built-in pitch-shift invariance.
- Attentive statistics pooling over time -> robust to degraded frames & vocal bursts.
- ONNX / INT8 / single-threaded SIMD WASM friendly ops only (Conv2d, BatchNorm,
  ReLU/SiLU, AdaptiveAvgPool, Linear).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn
import torch.nn.functional as F


class FreqGeMPool(nn.Module):
    """Generalized Mean (GeM) pooling over the frequency axis -> (B, C, T)."""

    def __init__(self, p: float = 3.0, eps: float = 1e-6) -> None:
        super().__init__()
        self.p = nn.Parameter(torch.tensor(p, dtype=torch.float32))
        self.eps = eps

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, F, T)
        p = self.p.clamp(1.0, 6.0)
        x = x.clamp(min=self.eps).pow(p)
        return x.mean(dim=2).pow(1.0 / p)


class AttentiveStatsPool(nn.Module):
    """Attentive statistics pooling over time: (B, C, T) -> (B, 2*C)."""

    def __init__(self, channels: int, bottleneck: int = 64) -> None:
        super().__init__()
        self.attn = nn.Sequential(
            nn.Conv1d(channels, bottleneck, kernel_size=1),
            nn.ReLU(inplace=True),
            nn.Conv1d(bottleneck, channels, kernel_size=1),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        w = torch.softmax(self.attn(x), dim=-1)  # (B, C, T)
        mean = (x * w).sum(dim=-1)
        var = ((x - mean.unsqueeze(-1)).pow(2) * w).sum(dim=-1).clamp(min=1e-6)
        std = torch.sqrt(var)
        return torch.cat([mean, std], dim=1)


class OrderedTemporalPool(nn.Module):
    """Order-preserving temporal pyramid pooling: (B, C, T) -> (B, K*C + C).

    Splits the time axis into K ordered segments (e.g. K=3 for [0-2s, 2-4s, 4-6s])
    plus global std, preserving temporal order for sharp offset matching & diagonal voting.
    """

    def __init__(self, channels: int, num_segments: int = 3) -> None:
        super().__init__()
        self.num_segments = num_segments
        self.seg_pool = nn.AdaptiveAvgPool1d(num_segments)
        self.out_dim = channels * (num_segments + 1)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        # x: (B, C, T)
        seg_means = self.seg_pool(x).flatten(1)  # (B, C * K)
        g_std = torch.sqrt(x.var(dim=-1, unbiased=False).clamp(min=1e-6))  # (B, C)
        return torch.cat([seg_means, g_std], dim=1)


# ---------------------------------------------------------------------------
# Candidate A: CQT-BCResNet (Broadcasted Residual Network adapted for CQT)
# ---------------------------------------------------------------------------


class BCResBlock(nn.Module):
    """Broadcasted residual block: 2D freq-depthwise conv + 1D temporal conv."""

    def __init__(self, in_c: int, out_c: int, stride_f: int = 1, stride_t: int = 1) -> None:
        super().__init__()
        self.use_proj = in_c != out_c or stride_f != 1 or stride_t != 1
        self.proj = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=(stride_f, stride_t), bias=False),
                nn.BatchNorm2d(out_c),
            )
            if self.use_proj
            else nn.Identity()
        )
        # f2: frequency-axis depthwise 2D conv (translation equivariant!)
        self.f2 = nn.Sequential(
            nn.Conv2d(
                in_c,
                out_c,
                kernel_size=1,
                bias=False,
            )
            if in_c != out_c
            else nn.Identity(),
            nn.BatchNorm2d(out_c) if in_c != out_c else nn.Identity(),
            nn.ReLU(inplace=True) if in_c != out_c else nn.Identity(),
            nn.Conv2d(
                out_c,
                out_c,
                kernel_size=(5, 1),
                stride=(stride_f, stride_t),
                padding=(2, 0),
                groups=out_c,
                bias=False,
            ),
            nn.BatchNorm2d(out_c),
            nn.ReLU(inplace=True),
        )
        # f1: 1D temporal depthwise-separable conv on freq-averaged features
        self.f1 = nn.Sequential(
            nn.Conv1d(out_c, out_c, kernel_size=5, padding=2, groups=out_c, bias=False),
            nn.BatchNorm1d(out_c),
            nn.ReLU(inplace=True),
            nn.Conv1d(out_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm1d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        res = self.proj(x)
        h = self.f2(x)  # (B, C, F', T')
        t_feat = h.mean(dim=2)  # (B, C, T')
        t_feat = self.f1(t_feat).unsqueeze(2)  # (B, C, 1, T')
        return F.relu(res + h + t_feat, inplace=True)


class CQTBCResNet(nn.Module):
    """Frequency-equivariant BC-ResNet for CQT short-clip song detection."""

    def __init__(self, base_c: int = 32, embed_dim: int = 128) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_c, int(base_c * 1.5), base_c * 2, base_c * 3
        # Stem with wider frequency kernel (7 bins) to capture musical intervals
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=(7, 5), stride=(2, 2), padding=(3, 2), bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            BCResBlock(c1, c1, stride_f=1, stride_t=1),
            BCResBlock(c1, c2, stride_f=2, stride_t=2),
            BCResBlock(c2, c2, stride_f=1, stride_t=1),
            BCResBlock(c2, c3, stride_f=2, stride_t=2),
            BCResBlock(c3, c3, stride_f=1, stride_t=1),
            BCResBlock(c3, c4, stride_f=2, stride_t=1),
            BCResBlock(c4, c4, stride_f=1, stride_t=1),
        )
        self.freq_pool = FreqGeMPool()
        self.time_pool = AttentiveStatsPool(c4, bottleneck=max(32, c4 // 2))
        self.head = nn.Linear(c4 * 2, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        h = self.freq_pool(h)
        h = self.time_pool(h)
        return F.normalize(self.head(h), p=2, dim=-1)


# ---------------------------------------------------------------------------
# Candidate B: CQT-MobileNetV3 (EfficientAT-Tiny style inverted residuals)
# ---------------------------------------------------------------------------


class InvResBlock(nn.Module):
    """MobileNetV2/V3-style inverted residual block with ReLU6 for clean INT8."""

    def __init__(
        self,
        in_c: int,
        out_c: int,
        expand: int = 3,
        kernel: tuple[int, int] = (3, 3),
        stride: tuple[int, int] = (1, 1),
    ) -> None:
        super().__init__()
        mid_c = in_c * expand
        self.use_res = in_c == out_c and stride == (1, 1)
        pad = (kernel[0] // 2, kernel[1] // 2)
        self.block = nn.Sequential(
            nn.Conv2d(in_c, mid_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(mid_c, mid_c, kernel_size=kernel, stride=stride, padding=pad, groups=mid_c, bias=False),
            nn.BatchNorm2d(mid_c),
            nn.ReLU6(inplace=True),
            nn.Conv2d(mid_c, out_c, kernel_size=1, bias=False),
            nn.BatchNorm2d(out_c),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        out = self.block(x)
        return x + out if self.use_res else out


class CQTMobileNet(nn.Module):
    """Lightweight MobileNet-style CQT encoder (EfficientAT-Tiny family)."""

    def __init__(self, width: float = 0.5, embed_dim: int = 128) -> None:
        super().__init__()

        def ch(c: int) -> int:
            return max(16, int(round(c * width / 8) * 8))

        c0, c1, c2, c3, c4 = ch(32), ch(48), ch(96), ch(144), ch(192)
        self.stem = nn.Sequential(
            nn.Conv2d(1, c0, kernel_size=(7, 5), stride=(2, 2), padding=(3, 2), bias=False),
            nn.BatchNorm2d(c0),
            nn.ReLU6(inplace=True),
        )
        self.stages = nn.Sequential(
            InvResBlock(c0, c1, expand=2, kernel=(5, 3), stride=(2, 2)),
            InvResBlock(c1, c1, expand=3, kernel=(3, 3), stride=(1, 1)),
            InvResBlock(c1, c2, expand=3, kernel=(5, 3), stride=(2, 2)),
            InvResBlock(c2, c2, expand=3, kernel=(3, 3), stride=(1, 1)),
            InvResBlock(c2, c3, expand=3, kernel=(3, 3), stride=(2, 1)),
            InvResBlock(c3, c3, expand=3, kernel=(3, 3), stride=(1, 1)),
            InvResBlock(c3, c4, expand=3, kernel=(3, 3), stride=(1, 1)),
        )
        self.freq_pool = FreqGeMPool()
        self.time_pool = AttentiveStatsPool(c4, bottleneck=max(32, c4 // 2))
        self.head = nn.Linear(c4 * 2, embed_dim)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        h = self.freq_pool(h)
        h = self.time_pool(h)
        return F.normalize(self.head(h), p=2, dim=-1)


# ---------------------------------------------------------------------------
# Candidate C: CQT-ResNet-Precision (Higher-capacity 2D ResNet for precision)
# ---------------------------------------------------------------------------


class BasicBlock2D(nn.Module):
    def __init__(
        self, in_c: int, out_c: int, stride: tuple[int, int] = (1, 1), dilation: int = 1, ibn: bool = False
    ) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.bn1 = IBN2d(out_c) if ibn else nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(
            out_c, out_c, kernel_size=3, padding=(1, dilation), dilation=(1, dilation), bias=False
        )
        self.bn2 = nn.BatchNorm2d(out_c)
        self.down = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if in_c != out_c or stride != (1, 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.bn1(self.conv1(x)), inplace=True)
        h = self.bn2(self.conv2(h))
        return F.relu(h + self.down(x), inplace=True)


class CQTResNetPrecision(nn.Module):
    """Precision-tier compact 2D ResNet (~1.33M params) with pitch-equivariant stem."""

    def __init__(self, base_c: int = 32, embed_dim: int = 128) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 4, base_c * 6
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=(7, 5), stride=(2, 2), padding=(3, 2), bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            BasicBlock2D(c1, c1, stride=(1, 1)),
            BasicBlock2D(c1, c2, stride=(2, 2)),
            BasicBlock2D(c2, c2, stride=(1, 1)),
            BasicBlock2D(c2, c3, stride=(2, 2)),
            BasicBlock2D(c3, c3, stride=(1, 1)),
            BasicBlock2D(c3, c4, stride=(2, 1)),
        )
        self.freq_pool = FreqGeMPool()
        self.time_pool = AttentiveStatsPool(c4, bottleneck=64)
        self.head = nn.Linear(c4 * 2, embed_dim)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        return self.time_pool(self.freq_pool(self.stages(self.stem(x))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.forward_features(x)), p=2, dim=-1)


class ChannelFreqGeMPool(nn.Module):
    """Frequency GeM with one learned exponent per channel, initialized to p=3."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.raw_p = nn.Parameter(torch.full((channels,), math.log(math.expm1(2.0))))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        p = (1.0 + F.softplus(self.raw_p)).clamp(1.0, 6.0).view(1, -1, 1)
        return x.clamp_min(1e-6).pow(p.unsqueeze(2)).mean(dim=2).pow(p.reciprocal())


class TemporalBottleneck(nn.Module):
    def __init__(self, channels: int, dilation: int) -> None:
        super().__init__()
        mid = channels // 2
        self.block = nn.Sequential(
            nn.Conv1d(channels, mid, 1, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, mid, 5, dilation=dilation, padding=2 * dilation, bias=False),
            nn.BatchNorm1d(mid),
            nn.ReLU(inplace=True),
            nn.Conv1d(mid, channels, 1, bias=False),
            nn.BatchNorm1d(channels),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.relu(x + self.block(x), inplace=True)


class CQTResNetCover(nn.Module):
    """Cover encoder with an octave-wide stem and dilated temporal context.

    `ibn` puts half InstanceNorm on the first convolution of the blocks in stages 1-3; stem, skip paths and stage 4 stay
    BatchNorm, because normalising the skip path too lost talk rejection (docs/experiments.md). `fine_freq` keeps the
    frequency axis at stage 3, so stage 4 ends at 4 semitones per bin instead of 8.
    """

    def __init__(
        self, base_c: int = 48, blocks: tuple[int, int, int, int] = (1, 2, 2, 2), embed_dim: int = 128,
        ibn: bool = False, fine_freq: bool = False,
    ) -> None:
        super().__init__()
        if len(blocks) != 4 or min(blocks) < 1:
            raise ValueError(f"expected four positive stage depths, got {blocks}")
        c = base_c
        self.stem = nn.Sequential(
            nn.Conv2d(1, c, (25, 5), stride=(2, 2), padding=(12, 2), bias=False),
            nn.BatchNorm2d(c),
            nn.ReLU(inplace=True),
        )
        if fine_freq:
            self.register_buffer("fine_freq", torch.ones(()))  # strides leave no other trace in a state dict
        layers = []
        in_c = c
        for stage, (depth, out_c, stride, dilation) in enumerate(zip(
            blocks, (c, 2 * c, 4 * c, 6 * c), ((1, 1), (2, 2), (1 if fine_freq else 2, 2), (2, 1)), (1, 2, 2, 2)
        )):
            layers.append(BasicBlock2D(in_c, out_c, stride, dilation, ibn and stage < 3))
            layers.extend(BasicBlock2D(out_c, out_c, dilation=dilation, ibn=ibn and stage < 3) for _ in range(depth - 1))
            in_c = out_c
        self.stages = nn.Sequential(*layers)
        self.freq_pool = ChannelFreqGeMPool(6 * c)
        self.neck = nn.Sequential(TemporalBottleneck(6 * c, dilation=1), TemporalBottleneck(6 * c, dilation=2))
        self.time_pool = AttentiveStatsPool(6 * c, bottleneck=72)
        self.bn = nn.BatchNorm1d(12 * c)
        self.head = nn.Linear(12 * c, embed_dim, bias=False)

    def forward_features(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        h = self.neck(self.freq_pool(h))
        return self.bn(self.time_pool(h))

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return F.normalize(self.head(self.forward_features(x)), p=2, dim=-1)


def load_encoder(path: str | "Path", device: str | torch.device = "cpu") -> nn.Module:
    """Load a Gate 1 or release ResNet from its state-dict structure."""
    from pathlib import Path

    sd = torch.load(Path(path), map_location=device, weights_only=True)
    if not isinstance(sd, dict) or "stem.0.weight" not in sd:
        raise ValueError(f"unsupported encoder checkpoint: {path}")
    base_c = int(sd["stem.0.weight"].shape[0])
    embed_dim = int(sd["head.weight"].shape[0])
    if "neck.0.block.0.weight" in sd:
        stage_indices = sorted({int(k.split(".")[1]) for k in sd if k.startswith("stages.") and k.split(".")[1].isdigit()})
        blocks = []
        for out_c in (base_c, 2 * base_c, 4 * base_c, 6 * base_c):
            count = 0
            for i in stage_indices:
                key = f"stages.{i}.conv1.weight"
                if key in sd and sd[key].shape[0] == out_c:
                    count += 1
                elif count:
                    blocks.append(count)
                    count = 0
            if count:
                blocks.append(count)
        if len(blocks) != 4:
            raise ValueError(f"cannot infer Cover stage depths from {path}: {blocks}")
        model = CQTResNetCover(base_c=base_c, blocks=tuple(blocks), embed_dim=embed_dim,
                               ibn="stages.0.bn1.inorm.weight" in sd, fine_freq="fine_freq" in sd)
    else:
        model = CQTResNetPrecision(base_c=base_c, embed_dim=embed_dim)
    model.load_state_dict(sd)
    return model.to(device)


class CQTResNetV2(nn.Module):
    """Precision-tier 2D CQT ResNet with order-preserving temporal pyramid head.

    Preserves within-shingle temporal order (3 ordered sub-windows + temporal
    depthwise conv) so multi-shingle slope-1 diagonal voting achieves high
    offset precision and sharp open-set null rejection.
    """

    def __init__(self, base_c: int = 32, embed_dim: int = 128, num_segments: int = 3) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 4, base_c * 6
        self.stem = nn.Sequential(
            nn.Conv2d(1, c1, kernel_size=(7, 5), stride=(2, 2), padding=(3, 2), bias=False),
            nn.BatchNorm2d(c1),
            nn.ReLU(inplace=True),
        )
        self.stages = nn.Sequential(
            BasicBlock2D(c1, c1, stride=(1, 1)),
            BasicBlock2D(c1, c2, stride=(2, 2)),
            BasicBlock2D(c2, c2, stride=(1, 1)),
            BasicBlock2D(c2, c3, stride=(2, 2)),
            BasicBlock2D(c3, c3, stride=(1, 1)),
            BasicBlock2D(c3, c4, stride=(2, 1)),
        )
        self.freq_pool = FreqGeMPool()
        self.temp_refine = nn.Sequential(
            nn.Conv1d(c4, c4, kernel_size=5, padding=2, groups=c4, bias=False),
            nn.BatchNorm1d(c4),
            nn.ReLU(inplace=True),
        )
        self.time_pool = OrderedTemporalPool(c4, num_segments=num_segments)
        self.head = nn.Sequential(
            nn.Linear(self.time_pool.out_dim, embed_dim),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = self.stages(self.stem(x))
        h = self.freq_pool(h)  # (B, C, T')
        h = h + self.temp_refine(h)
        h = self.time_pool(h)  # (B, C*(K+1))
        return F.normalize(self.head(h), p=2, dim=-1)


def cqt_to_3ch(x: torch.Tensor) -> torch.Tensor:
    """Expand 1-ch log-CQT (B, 1, F, T) -> 3-ch (B, 3, F, T) on GPU/CPU in <0.3 ms:
      Ch 0: Harmonic-enhanced CQT (temporal smoothing -> chords & melody)
      Ch 1: Onset / Percussive Flux (ReLU(x[t] - x[t-1]) -> drums, rhythm, attacks)
      Ch 2: Formant / Spectral-Envelope Motion (freq-smoothed temporal delta ->
            captures sung vowel/lyric & envelope transitions while stripping static singer timbre)
    All 3 channels stay strictly pitch-shift equivariant on the CQT frequency axis!
    """
    # Ch 0: Harmonic (5-frame = 200ms temporal smoothing)
    harm = F.avg_pool2d(x, kernel_size=(1, 5), stride=1, padding=(0, 2))
    # Ch 1: Onset flux (positive temporal derivative)
    diff_t = x[:, :, :, 1:] - x[:, :, :, :-1]
    flux = F.relu(F.pad(diff_t, (1, 0)))
    # Ch 2: Formant / spectral-envelope motion (smooth across 11 freq bins ~5.5 semitones, then temporal delta)
    env = F.avg_pool2d(x, kernel_size=(11, 3), stride=1, padding=(5, 1))
    env_dt = env[:, :, :, 1:] - env[:, :, :, :-1]
    formant_motion = F.pad(env_dt, (1, 0))
    return torch.cat([harm, flux, formant_motion], dim=1)


class IBN2d(nn.Module):
    """IBN-a normalization: half InstanceNorm (strips mic/singer/mastering style), half BatchNorm."""

    def __init__(self, channels: int) -> None:
        super().__init__()
        self.half_c = channels // 2
        self.inorm = nn.InstanceNorm2d(self.half_c, affine=True)
        self.bnorm = nn.BatchNorm2d(channels - self.half_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        x1, x2 = x.split([self.half_c, x.shape[1] - self.half_c], dim=1)
        return torch.cat([self.inorm(x1), self.bnorm(x2)], dim=1)


class IBNBasicBlock2D(nn.Module):
    def __init__(self, in_c: int, out_c: int, stride: tuple[int, int] = (1, 1), use_ibn: bool = True) -> None:
        super().__init__()
        self.conv1 = nn.Conv2d(in_c, out_c, kernel_size=3, stride=stride, padding=1, bias=False)
        self.norm1 = IBN2d(out_c) if use_ibn else nn.BatchNorm2d(out_c)
        self.conv2 = nn.Conv2d(out_c, out_c, kernel_size=3, stride=1, padding=1, bias=False)
        self.norm2 = nn.BatchNorm2d(out_c)
        self.down = (
            nn.Sequential(
                nn.Conv2d(in_c, out_c, kernel_size=1, stride=stride, bias=False),
                nn.BatchNorm2d(out_c),
            )
            if in_c != out_c or stride != (1, 1)
            else nn.Identity()
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = F.relu(self.norm1(self.conv1(x)), inplace=True)
        h = self.norm2(self.conv2(h))
        return F.relu(h + self.down(x), inplace=True)


class MultiScalePitchStem(nn.Module):
    """Parallel pitch-interval stem (3, 7, 13 freq bins = semitone, fifth, octave) on 3-ch CQT."""

    def __init__(self, out_c: int = 32) -> None:
        super().__init__()
        c_a = out_c // 2
        c_b = out_c // 4
        c_c = out_c - c_a - c_b
        self.b1 = nn.Conv2d(3, c_a, kernel_size=(3, 5), stride=(2, 2), padding=(1, 2), bias=False)
        self.b2 = nn.Conv2d(3, c_b, kernel_size=(7, 5), stride=(2, 2), padding=(3, 2), bias=False)
        self.b3 = nn.Conv2d(3, c_c, kernel_size=(13, 3), stride=(2, 2), padding=(6, 1), bias=False)
        self.norm = IBN2d(out_c)

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        h = torch.cat([self.b1(x), self.b2(x), self.b3(x)], dim=1)
        return F.relu(self.norm(h), inplace=True)


class CQTResNetIBN(nn.Module):
    """Universal Singer-Invariant 3-ch CQT-ResNet-IBN with Dual Output:
      - `forward(x)` -> (B, 128) global L2-normalized shingle embedding for fast Stage-1 recall
      - `forward_with_frames(x)` -> ((B, 128) global emb, (B, T', 32) L2-normalized frame sequence
        for Stage-2 Top-5 slope-1 sequence verification!)
    """

    def __init__(self, base_c: int = 32, embed_dim: int = 128, frame_dim: int = 32) -> None:
        super().__init__()
        c1, c2, c3, c4 = base_c, base_c * 2, base_c * 4, base_c * 6
        self.stem = MultiScalePitchStem(c1)
        self.stages = nn.Sequential(
            IBNBasicBlock2D(c1, c1, stride=(1, 1), use_ibn=True),
            IBNBasicBlock2D(c1, c2, stride=(2, 2), use_ibn=True),
            IBNBasicBlock2D(c2, c2, stride=(1, 1), use_ibn=True),
            IBNBasicBlock2D(c2, c3, stride=(2, 2), use_ibn=True),
            IBNBasicBlock2D(c3, c3, stride=(1, 1), use_ibn=False),
            IBNBasicBlock2D(c3, c4, stride=(2, 1), use_ibn=False),
        )
        self.freq_pool = FreqGeMPool()
        self.time_pool = AttentiveStatsPool(c4, bottleneck=64)
        self.head = nn.Linear(c4 * 2, embed_dim)
        # Compact frame-level projection for Stage-2 Top-5 sequence verification (~0.006M params)
        self.frame_head = nn.Conv1d(c4, frame_dim, kernel_size=1)

    def forward_with_frames(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        x3 = cqt_to_3ch(x)
        h = self.stages(self.stem(x3))
        h_seq = self.freq_pool(h)  # (B, c4, T')  T'=25 for 8.0s
        g = F.normalize(self.head(self.time_pool(h_seq)), p=2, dim=-1)  # (B, 128)
        f = F.normalize(self.frame_head(h_seq), p=2, dim=1).transpose(1, 2)  # (B, T', 32)
        return g, f

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        g, _ = self.forward_with_frames(x)
        return g


def count_params(model: nn.Module) -> int:
    return sum(p.numel() for p in model.parameters())
