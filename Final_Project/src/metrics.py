"""Device-resident evaluation for generation, detection and medical prediction."""

from __future__ import annotations

import torch
from torch import Tensor


def roc(labels: Tensor, scores: Tensor) -> tuple[Tensor, Tensor, Tensor]:
    order = scores.argsort(descending=True)
    scores, labels = scores[order], labels[order].float()
    boundary = torch.cat((scores[:-1] != scores[1:], scores.new_ones(1, dtype=torch.bool)))
    tpr = labels.cumsum(0)[boundary] / labels.sum()
    negative = 1 - labels
    fpr = negative.cumsum(0)[boundary] / negative.sum()
    return torch.cat((fpr.new_zeros(1), fpr)), torch.cat((tpr.new_zeros(1), tpr)), scores[boundary]


def clinical(labels: Tensor, scores: Tensor, val_labels: Tensor, val_scores: Tensor) -> dict:
    fpr, tpr, thresholds = roc(val_labels, val_scores)
    cutoff = thresholds[(tpr[1:] - fpr[1:]).argmax()]
    fpr, tpr, _ = roc(labels, scores)
    predicted = scores >= cutoff
    positive = labels.bool()
    tp = int((predicted & positive).sum().item())
    fp = int((predicted & ~positive).sum().item())
    tn = int((~predicted & ~positive).sum().item())
    fn = int((~predicted & positive).sum().item())
    return {
        "auc": torch.trapz(tpr, fpr).item(), "validation_threshold": cutoff.item(),
        "sensitivity": tp / (tp + fn), "specificity": tn / (tn + fp),
        "ppv": tp / (tp + fp) if tp + fp else None,
        "npv": tn / (tn + fn) if tn + fn else None,
        "tp": tp, "fp": fp, "tn": tn, "fn": fn,
    }


def frechet(real: Tensor, fake: Tensor) -> float:
    a, b = real.double(), fake.double()
    ma, mb = a.mean(0), b.mean(0)
    a, b = a - ma, b - mb
    ca, cb = a.T @ a / (len(a) - 1), b.T @ b / (len(b) - 1)
    values, vectors = torch.linalg.eigh(ca)
    root = (vectors * values.clamp_min(0).sqrt()) @ vectors.T
    product = root @ cb @ root
    overlap = torch.linalg.eigvalsh((product + product.T) / 2).clamp_min(0).sqrt().sum()
    distance = (ma - mb).square().sum() + ca.trace() + cb.trace() - 2 * overlap
    return distance.clamp_min(0).item()


def balanced_accuracy(real_logits: Tensor, fake_logits: Tensor) -> Tensor:
    """Mean of the real acceptance and the synthetic rejection rates (logit >= 0 accepts)."""
    return ((real_logits >= 0).float().mean() + (fake_logits < 0).float().mean()) / 2
