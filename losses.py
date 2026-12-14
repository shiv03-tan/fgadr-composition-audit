"""Losses: lesion segmentation (Dice + focal), CORN ordinal loss, lesion-grade consistency."""
import torch
import torch.nn.functional as F


def seg_loss(logits, target, avail, gamma=2.0, eps=1.0):
    """Dice + focal BCE per lesion channel; channels without annotation (avail=0) are ignored."""
    logits = logits.float()
    w = avail[:, :, None, None]                                  # B,L,1,1
    if w.sum() == 0:
        return logits.sum() * 0
    prob = torch.sigmoid(logits)
    bce = F.binary_cross_entropy_with_logits(logits, target, reduction="none")
    pt = torch.exp(-bce)
    focal = ((1 - pt) ** gamma * bce * w).sum() / (w.sum() * logits.shape[2] * logits.shape[3])
    inter = (prob * target * w).sum((0, 2, 3))
    denom = ((prob + target) * w).sum((0, 2, 3))
    present = avail.sum(0) > 0
    dice = 1 - (2 * inter + eps) / (denom + eps)
    return dice[present].mean() + focal


def corn_loss(logits, y, K):
    """CORN (Shi et al., 2023): task k is trained only on samples with y >= k."""
    logits = logits.float()
    total, n = logits.sum() * 0, 0
    for k in range(K - 1):
        m = y >= k
        if m.any():
            total = total + F.binary_cross_entropy_with_logits(
                logits[m, k], (y[m] > k).float(), reduction="sum")
            n += int(m.sum())
    return total / max(n, 1)


def corn_loss_per_sample(logits, y, K):
    """Per-sample CORN loss (mean over the tasks each sample takes part in)."""
    logits = logits.float()
    tot = logits.new_zeros(len(y)); cnt = logits.new_zeros(len(y))
    for k in range(K - 1):
        m = (y >= k).float()
        bce = F.binary_cross_entropy_with_logits(logits[:, k], (y > k).float(), reduction="none")
        tot = tot + bce * m; cnt = cnt + m
    return tot / cnt.clamp_min(1.0)


def consistency_loss(cum, ev, margin=0.05, levels=(0, 1, 2, 3)):
    """Penalise grade probability not supported by segmented lesion evidence (selected rule levels only)."""
    lv = list(levels)
    loss = F.relu(cum[:, lv] - ev[:, lv] - margin).pow(2).sum(1)
    if 3 in lv:   # missed PDR when NV is clearly segmented
        loss = loss + F.relu(ev[:, 3] - cum[:, 3] - margin).pow(2)
    return loss.mean()
