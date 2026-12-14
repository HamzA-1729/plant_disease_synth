"""Unit tests for border flood-fill masking, compositing, McNemar, Wilson CI, and Audit 2."""

import random

import numpy as np
from PIL import Image
import torch

from plant_disease_synth.bg_augment import (
    composite_leaf_on_background,
    compute_mask_iou,
    evaluate_memorization_audit2,
    extract_leaf_mask_floodfill,
    majority_vote_with_softmax_tiebreak,
    mcnemar_exact_test,
    wilson_ci,
)


def test_floodfill_preserves_interior_brown_lesion():
    # 64x64 grey studio background (140, 140, 140)
    arr = np.full((64, 64, 3), 140, dtype=np.uint8)
    # Green leaf in center [12:52, 12:52]
    arr[12:52, 12:52] = (40, 160, 40)
    # Brown/grey lesion inside the leaf [26:38, 26:38] — same color as background!
    # Global color thresholding would strip this; border flood-fill + hole-fill MUST keep it.
    arr[26:38, 26:38] = (140, 140, 140)

    gt = np.zeros((64, 64), dtype=bool)
    gt[12:52, 12:52] = True

    mask = extract_leaf_mask_floodfill(arr, color_tol=20.0)
    assert compute_mask_iou(mask, gt) == 1.0
    assert mask[30, 30]  # Interior lesion preserved


def test_composite_leaf_on_background_runs_and_preserves_shape():
    arr = np.full((64, 64, 3), 150, dtype=np.uint8)
    arr[12:52, 12:52] = (30, 150, 40)
    im = Image.fromarray(arr)
    out = composite_leaf_on_background(im, p_bg=1.0, rng=random.Random(42))
    assert out.size == (64, 64)
    # Corner pixel should no longer be uniform 150 grey
    assert out.getpixel((0, 0)) != (150, 150, 150)


def test_wilson_ci_and_mcnemar_exact():
    lo, hi = wilson_ci(37, 228)
    assert 0.11 < lo < 0.13 and 0.21 < hi < 0.22

    # 7-image gap with 25 discordant pairs -> not statistically detectable at alpha=0.05
    labels = [0] * 100
    preds_a = [0] * 16 + [1] * 9 + [0] * 75
    preds_b = [1] * 16 + [0] * 9 + [0] * 75
    res = mcnemar_exact_test(preds_a, preds_b, labels)
    assert res["n_a_only_correct"] == 16 and res["n_b_only_correct"] == 9
    assert not res["detectable"] and res["verdict"] == "no_detectable_difference"


def test_majority_vote_with_softmax_tiebreak():
    # Sample 0: clear 2-1 majority for class 1
    # Sample 1: 3-way tie (0, 1, 2) -> broken by highest mean softmax (class 2)
    p1 = torch.tensor([[0.1, 0.8, 0.1], [0.50, 0.20, 0.30]])
    p2 = torch.tensor([[0.1, 0.8, 0.1], [0.20, 0.50, 0.30]])
    p3 = torch.tensor([[0.9, 0.05, 0.05], [0.05, 0.05, 0.90]])
    preds = majority_vote_with_softmax_tiebreak([p1, p2, p3])
    assert preds.tolist() == [1, 2]


def test_audit2_memorization_decision_rule():
    clean = evaluate_memorization_audit2([0.85, 0.86, 0.87], [0.80, 0.88, 0.92])
    assert not clean["memorization_flagged"]

    mem = evaluate_memorization_audit2([0.95, 0.96, 0.97], [0.80, 0.88, 0.92])
    assert mem["memorization_flagged"]
