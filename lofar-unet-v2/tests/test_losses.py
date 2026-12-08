"""Loss behaviour at the extremes."""

from __future__ import annotations

import pytest
import torch
import torch.nn.functional as F

from lofar_unet.losses import CombinedLoss, contrastive_loss, dice_loss, info_nce_loss, segmentation_loss


def _unit(vec):
    return F.normalize(vec, p=2, dim=1)


def test_contrastive_identical_match_is_zero():
    z = _unit(torch.randn(4, 8))
    loss = contrastive_loss(z, z.clone(), torch.ones(4), margin=1.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-8)


def test_contrastive_separated_mismatch_is_zero():
    z1 = _unit(torch.ones(2, 8))
    z2 = -z1  # distance = 2 >= margin
    loss = contrastive_loss(z1, z2, torch.zeros(2), margin=1.0)
    assert loss.item() == pytest.approx(0.0, abs=1e-8)


def test_contrastive_penalises_wrong_side():
    z1 = _unit(torch.ones(2, 8))
    matched_far = contrastive_loss(z1, -z1, torch.ones(2), margin=1.0)
    mismatched_close = contrastive_loss(z1, z1.clone(), torch.zeros(2), margin=1.0)
    assert matched_far.item() > 0.5
    assert mismatched_close.item() > 0.5


def test_dice_perfect_and_empty():
    target = torch.zeros(2, 1, 16, 16)
    target[0, 0, 4:8, 4:8] = 1.0
    logits_perfect = torch.where(target > 0.5, torch.tensor(20.0), torch.tensor(-20.0))
    assert dice_loss(logits_perfect, target).item() < 1e-3
    # all-empty target with all-negative prediction is also (near) perfect
    empty = torch.zeros(1, 1, 16, 16)
    assert dice_loss(torch.full((1, 1, 16, 16), -20.0), empty).item() < 1e-3
    assert segmentation_loss(logits_perfect, target).item() < 0.01


def test_infonce_prefers_correct_alignment():
    z1 = _unit(torch.randn(6, 16))
    labels = torch.ones(6)
    aligned = info_nce_loss(z1, z1.clone(), labels, temperature=0.1)
    shuffled = info_nce_loss(z1, z1[torch.randperm(6)], labels, temperature=0.1)
    assert aligned.item() < shuffled.item()


def test_infonce_no_positives_is_zero():
    z = _unit(torch.randn(4, 8))
    assert info_nce_loss(z, z, torch.zeros(4), temperature=0.1).item() == 0.0


def test_infonce_penalises_similar_mismatched_pair():
    basis = torch.eye(8)
    labels = torch.tensor([1.0, 0.0])
    z1 = basis[[0, 4]]
    # the label-0 pair is orthogonal to the matched pair either way; only its in-pair similarity changes
    near_miss = info_nce_loss(z1, basis[[0, 4]], labels, temperature=0.1)
    separated = info_nce_loss(z1, basis[[0, 5]], labels, temperature=0.1)
    assert near_miss.item() > separated.item()


def test_combined_loss_margin_validation():
    with pytest.raises(ValueError):
        CombinedLoss(margin=2.5)  # distances live in [0, 2]
    CombinedLoss(margin=2.5, loss_type="infonce")  # margin unused -> allowed


def test_combined_loss_components():
    loss_fn = CombinedLoss(alpha=0.5, margin=1.0)
    logits = torch.randn(4, 1, 16, 16)
    masks = (torch.rand(4, 1, 16, 16) > 0.9).float()
    z1, z2 = _unit(torch.randn(4, 8)), _unit(torch.randn(4, 8))
    labels = torch.tensor([1.0, 0.0, 1.0, 0.0])
    total, seg, embed = loss_fn(logits, masks, logits.clone(), masks.clone(), z1, z2, labels)
    assert total.item() == pytest.approx(seg.item() + 0.5 * embed.item(), rel=1e-5)
