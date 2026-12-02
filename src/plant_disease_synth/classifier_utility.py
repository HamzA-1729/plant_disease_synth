"""Downstream classifier utility evaluation, VAE preservation gate, and class-fidelity check."""

from __future__ import annotations

import math
from dataclasses import dataclass
from typing import Sequence

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score


@dataclass(frozen=True)
class GateResult:
    """Result of a pre-registered numeric pass/fail gate."""

    passed: bool
    overall_drop_pp: float
    rare_f1_drop_pp: float
    reason: str


@dataclass(frozen=True)
class FidelityResult:
    """Result of Gate 4: real-trained classifier recognizing generated images."""

    passed: bool
    overall_accuracy: float
    per_class_accuracy: dict[str, float]


@dataclass(frozen=True)
class SeedSummary:
    """Mean, std, and 95% confidence interval across >= 3 classifier seeds."""

    n_seeds: int
    mean: float
    std: float
    ci95_half_width: float


def evaluate_vae_preservation_gate(
    acc_raw: float,
    acc_recon: float,
    rare_f1_raw: float,
    rare_f1_recon: float,
    max_overall_drop_pp: float = 2.0,
    max_rare_f1_drop_pp: float = 5.0,
) -> GateResult:
    """Gate 1: verify 8x VAE compression preserves disease lesions within pre-registered bounds."""
    overall_drop_pp = (acc_raw - acc_recon) * 100.0
    rare_f1_drop_pp = (rare_f1_raw - rare_f1_recon) * 100.0
    passed = (overall_drop_pp <= max_overall_drop_pp) and (rare_f1_drop_pp <= max_rare_f1_drop_pp)
    reason = (
        "PASS: VAE reconstructions preserve disease lesions within pre-registered thresholds."
        if passed
        else (
            f"FAIL: overall drop {overall_drop_pp:.2f}pp (limit {max_overall_drop_pp:.1f}pp), "
            f"rare macro-F1 drop {rare_f1_drop_pp:.2f}pp (limit {max_rare_f1_drop_pp:.1f}pp)."
        )
    )
    return GateResult(
        passed=passed,
        overall_drop_pp=overall_drop_pp,
        rare_f1_drop_pp=rare_f1_drop_pp,
        reason=reason,
    )


def evaluate_class_fidelity(
    preds: Sequence[int],
    requested_classes: Sequence[int],
    class_names: Sequence[str],
    min_overall_acc: float = 0.70,
) -> FidelityResult:
    """Gate 4: check whether a real-trained classifier recognizes generated images."""
    y_true = np.asarray(requested_classes, dtype=np.int64)
    y_pred = np.asarray(preds, dtype=np.int64)
    overall = float(accuracy_score(y_true, y_pred))

    per_class: dict[str, float] = {}
    for cid, name in enumerate(class_names):
        mask = y_true == cid
        if mask.any():
            per_class[name] = float((y_pred[mask] == cid).mean())

    return FidelityResult(
        passed=overall >= min_overall_acc,
        overall_accuracy=overall,
        per_class_accuracy=per_class,
    )


def compute_rare_macro_f1(
    y_true: Sequence[int],
    y_pred: Sequence[int],
    rare_class_ids: Sequence[int],
) -> float:
    """Compute macro-F1 restricted strictly to the rare class IDs."""
    return float(
        f1_score(y_true, y_pred, labels=list(rare_class_ids), average="macro", zero_division=0)
    )


def summarize_multi_seed_metrics(scores: Sequence[float]) -> SeedSummary:
    """Compute mean, sample std, and exact Student-t 95% CI half-width across multiple seeds."""
    if len(scores) < 2:
        raise ValueError(f"Expected >= 2 seed scores for CI, got {len(scores)}.")
    from scipy.stats import t as student_t

    arr = np.asarray(scores, dtype=np.float64)
    n = len(arr)
    mean = float(arr.mean())
    std = float(arr.std(ddof=1))
    t_crit = float(student_t.ppf(0.975, df=n - 1))  # 4.303 for n=3 (df=2)
    ci95 = t_crit * std / math.sqrt(n)
    return SeedSummary(n_seeds=n, mean=mean, std=std, ci95_half_width=ci95)


def compute_class_weights(train_labels: Sequence[int], num_classes: int) -> torch.Tensor:
    """Inverse-frequency class weights normalized to mean 1.0 for baseline (b)."""
    counts = np.bincount(np.asarray(train_labels, dtype=np.int64), minlength=num_classes).astype(
        np.float64
    )
    weights = np.where(counts > 0, 1.0 / np.maximum(counts, 1.0), 0.0)
    weights = weights / np.maximum(weights[counts > 0].mean(), 1e-8)
    return torch.tensor(weights, dtype=torch.float32)


def build_classifier(num_classes: int = 38, pretrained: bool = True) -> nn.Module:
    """Build a ResNet-18 classifier for downstream PlantVillage & PlantDoc utility evaluation."""
    from torchvision.models import ResNet18_Weights, resnet18

    weights = ResNet18_Weights.DEFAULT if pretrained else None
    model = resnet18(weights=weights)
    model.fc = nn.Linear(model.fc.in_features, num_classes)
    return model
