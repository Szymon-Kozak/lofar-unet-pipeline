"""Losses: segmentation (BCE + Dice) combined with an embedding loss.

Embedding options:
    * "contrastive" (default): classic margin-based pair loss, compatible with
      the downstream distance-threshold workflow.
    * "infonce": supervised InfoNCE; a label-1 pair competes against all
      in-batch cross-pairs and against the label-0 pairs themselves.
"""

from __future__ import annotations

import torch
import torch.nn.functional as F
from torch import nn


def dice_loss(logits: torch.Tensor, target: torch.Tensor, eps: float = 1.0) -> torch.Tensor:
    """Soft Dice loss, robust to empty masks via the eps smoothing term."""
    probs = torch.sigmoid(logits)
    dims = tuple(range(1, logits.ndim))
    intersection = (probs * target).sum(dim=dims)
    denominator = probs.sum(dim=dims) + target.sum(dim=dims)
    dice = (2.0 * intersection + eps) / (denominator + eps)
    return (1.0 - dice).mean()


def segmentation_loss(logits: torch.Tensor, target: torch.Tensor) -> torch.Tensor:
    return F.binary_cross_entropy_with_logits(logits, target) + dice_loss(logits, target)


def contrastive_loss(z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor, margin: float) -> torch.Tensor:
    distance = F.pairwise_distance(z1, z2)
    positive = labels * distance.pow(2)
    negative = (1.0 - labels) * F.relu(margin - distance).pow(2)
    return (positive + negative).mean()


def info_nce_loss(z1: torch.Tensor, z2: torch.Tensor, labels: torch.Tensor, temperature: float) -> torch.Tensor:
    """Supervised InfoNCE over pair similarities.

    Each label-1 pair has to out-score every cross-pair in the batch and the
    in-pair similarity of every label-0 pair, so near-miss (hard-negative)
    pairs are pushed below the matches.
    """
    sim = z1 @ z2.t() / temperature  # cosine similarity (embeddings are unit-norm)
    positive_rows = labels > 0.5
    if not bool(positive_rows.any()):
        return z1.sum() * 0.0
    mismatched = sim.diagonal()[~positive_rows].expand(int(positive_rows.sum()), -1)
    targets = torch.arange(z1.shape[0], device=z1.device)[positive_rows]
    loss_12 = F.cross_entropy(torch.cat([sim[positive_rows], mismatched], dim=1), targets)
    loss_21 = F.cross_entropy(torch.cat([sim.t()[positive_rows], mismatched], dim=1), targets)
    return 0.5 * (loss_12 + loss_21)


class CombinedLoss(nn.Module):
    """total = seg(frame1) + seg(frame2) + alpha * embedding_loss."""

    def __init__(self, alpha: float = 0.5, margin: float = 1.0, loss_type: str = "contrastive", temperature: float = 0.1):
        super().__init__()
        if loss_type not in ("contrastive", "infonce"):
            raise ValueError(f"Unknown loss_type: {loss_type}")
        if loss_type == "contrastive" and not 0.0 < margin < 2.0:
            raise ValueError(
                f"margin={margin} is invalid: embeddings are L2-normalised so pair distances "
                "lie in [0, 2]; the margin must be inside (0, 2)."
            )
        self.alpha = alpha
        self.margin = margin
        self.loss_type = loss_type
        self.temperature = temperature

    def forward(
        self,
        logits1: torch.Tensor,
        mask1: torch.Tensor,
        logits2: torch.Tensor,
        mask2: torch.Tensor,
        z1: torch.Tensor,
        z2: torch.Tensor,
        labels: torch.Tensor,
    ) -> tuple[torch.Tensor, torch.Tensor, torch.Tensor]:
        seg = segmentation_loss(logits1, mask1) + segmentation_loss(logits2, mask2)
        if self.loss_type == "contrastive":
            embed = contrastive_loss(z1, z2, labels, self.margin)
        else:
            embed = info_nce_loss(z1, z2, labels, self.temperature)
        total = seg + self.alpha * embed
        return total, seg, embed
