"""Contrastive / metric-learning training utilities for short-clip song detection."""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


class ShingleContrastiveLoss(nn.Module):
    """Symmetric InfoNCE (NT-Xent) loss for (reference_shingle, live_query_shingle) pairs.

    Optionally accepts extra hard-negative embeddings (e.g. talk/BGM clips) that
    are pushed away from all positive reference shingles in the batch.
    """

    def __init__(self, temperature: float = 0.07) -> None:
        super().__init__()
        self.temperature = temperature

    def forward(
        self,
        z_ref: torch.Tensor,
        z_qry: torch.Tensor,
        z_neg: torch.Tensor | None = None,
    ) -> torch.Tensor:
        # z_ref, z_qry: (B, D) L2-normalized
        B = z_ref.shape[0]
        labels = torch.arange(B, device=z_ref.device)

        # Query -> Reference (+ optional hard negatives as extra distractors)
        if z_neg is not None and z_neg.shape[0] > 0:
            all_ref = torch.cat([z_ref, z_neg], dim=0)  # (B + K, D)
            all_qry = torch.cat([z_qry, z_neg], dim=0)
        else:
            all_ref = z_ref
            all_qry = z_qry

        logits_q2r = (z_qry @ all_ref.T) / self.temperature
        logits_r2q = (z_ref @ all_qry.T) / self.temperature
        loss = 0.5 * (
            F.cross_entropy(logits_q2r, labels) + F.cross_entropy(logits_r2q, labels)
        )
        return loss


def cqt_augment_batch(
    x: torch.Tensor,
    max_shift_bins: int = 12,
    freq_mask_bins: int = 10,
    time_mask_frames: int = 18,
    noise_std: float = 0.15,
) -> torch.Tensor:
    """Fast GPU spectrogram augmentations on (B, 1, F, T) log-CQT tensors.

    - Vertical shift along frequency axis (exact semitone pitch shift on CQT!)
    - Mild additive Gaussian noise + random gain/bias jitter
    - SpecAugment (frequency & time masking) for robustness to vocal bursts/TTS
    """
    B, _, F_bins, T_frames = x.shape
    out = x.clone()

    # Random vertical shift per sample (zero-padded, not circular, matching real CQT shift)
    if max_shift_bins > 0:
        shifts = torch.randint(-max_shift_bins, max_shift_bins + 1, (B,), device=x.device)
        for i in range(B):
            s = int(shifts[i].item())
            if s > 0:
                out[i, :, s:, :] = x[i, :, :-s, :]
                out[i, :, :s, :] = 0.0
            elif s < 0:
                out[i, :, :s, :] = x[i, :, -s:, :]
                out[i, :, s:, :] = 0.0

    # Random SpecAugment masks
    for i in range(B):
        if freq_mask_bins > 0 and torch.rand(1).item() < 0.7:
            fw = int(torch.randint(1, freq_mask_bins + 1, (1,)).item())
            f0 = int(torch.randint(0, max(1, F_bins - fw), (1,)).item())
            out[i, :, f0 : f0 + fw, :] = 0.0
        if time_mask_frames > 0 and torch.rand(1).item() < 0.7:
            tw = int(torch.randint(1, time_mask_frames + 1, (1,)).item())
            t0 = int(torch.randint(0, max(1, T_frames - tw), (1,)).item())
            out[i, :, :, t0 : t0 + tw] = 0.0

    if noise_std > 0:
        out = out + torch.randn_like(out) * (noise_std * torch.rand((B, 1, 1, 1), device=x.device))

    # Re-normalize per shingle (CMVN)
    mean = out.mean(dim=(2, 3), keepdim=True)
    std = out.std(dim=(2, 3), keepdim=True).clamp(min=1e-4)
    return (out - mean) / std
