"""Siamese U-Net: signal segmentation head + contrastive projection head.

Differences from v1:
    * ``torch.nn.functional`` is actually imported (v1 crashed on first forward).
    * The decoder emits raw logits for a *signal mask* (segmentation) instead of
      a sigmoid-squashed reconstruction of z-scored data, which could never fit.
    * Double-conv blocks (standard U-Net) for more capacity per level.

The projection head embeds the bottleneck into an L2-normalised latent vector,
so pairwise Euclidean distances live in [0, 2].
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def _group_norm(channels: int, groups: int = 8) -> nn.Module:
    return nn.GroupNorm(min(groups, channels), channels)


class UNet(nn.Module):
    def __init__(self, in_channels: int = 1, out_channels: int = 1, latent_dim: int = 512):
        super().__init__()
        self.latent_dim = latent_dim

        self.enc1 = self._conv_block(in_channels, 32)
        self.enc2 = self._conv_block(32, 64)
        self.enc3 = self._conv_block(64, 128)
        self.pool = nn.MaxPool2d(2)

        self.bottleneck = self._conv_block(128, 128)

        self.up3 = nn.ConvTranspose2d(128, 128, kernel_size=2, stride=2)
        self.dec3 = self._conv_block(256, 128)
        self.up2 = nn.ConvTranspose2d(128, 64, kernel_size=2, stride=2)
        self.dec2 = self._conv_block(128, 64)
        self.up1 = nn.ConvTranspose2d(64, 32, kernel_size=2, stride=2)
        self.dec1 = self._conv_block(64, 32)

        self.out_conv = nn.Conv2d(32, out_channels, kernel_size=1)

        self.projection_head = nn.Sequential(
            nn.AdaptiveAvgPool2d((4, 4)),
            nn.Flatten(),
            nn.Linear(128 * 4 * 4, 1024),
            nn.ReLU(inplace=True),
            nn.Linear(1024, latent_dim),
        )

    @staticmethod
    def _conv_block(ch_in: int, ch_out: int) -> nn.Module:
        return nn.Sequential(
            nn.Conv2d(ch_in, ch_out, kernel_size=3, padding=1),
            _group_norm(ch_out),
            nn.ReLU(inplace=True),
            nn.Conv2d(ch_out, ch_out, kernel_size=3, padding=1),
            _group_norm(ch_out),
            nn.ReLU(inplace=True),
        )

    def _encode(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor, torch.Tensor]:
        e1 = self.enc1(x)
        e2 = self.enc2(self.pool(e1))
        e3 = self.enc3(self.pool(e2))
        return e1, e2, e3, self.bottleneck(self.pool(e3))

    def embed(self, x: torch.Tensor) -> torch.Tensor:
        """L2-normalised embedding from encoder and projection head; the decoder (68% of the compute) is skipped."""
        *_, b = self._encode(x)
        return F.normalize(self.projection_head(b), p=2, dim=1)

    def forward(self, x: torch.Tensor) -> tuple[torch.Tensor, torch.Tensor]:
        """Returns (mask_logits, z) with z L2-normalised along dim 1."""
        e1, e2, e3, b = self._encode(x)
        z = self.projection_head(b)
        z = F.normalize(z, p=2, dim=1)

        d3 = self.dec3(torch.cat([self.up3(b), e3], dim=1))
        d2 = self.dec2(torch.cat([self.up2(d3), e2], dim=1))
        d1 = self.dec1(torch.cat([self.up1(d2), e1], dim=1))

        mask_logits = self.out_conv(d1)
        return mask_logits, z
