"""Background compositing, lesion-safe border flood-fill masking, and Paper #1 stats.

Implements:
  - Border flood-fill foreground leaf mask extraction (preserves interior brown/yellow
    lesions, unlike global HSV color thresholds) + IoU validation helper.
  - All-class outdoor-texture background compositing (fixed ``p_bg=0.5`` across all
    classes so background is never a label shortcut).
  - Exact 95% Wilson confidence intervals, exact two-sided binomial McNemar's test,
    3-seed majority vote with softmax-averaging tie-break, and Audit 2 memorization
    decision rule.
"""

from __future__ import annotations

from collections import deque
import math
from pathlib import Path
import random

import numpy as np
from PIL import Image
from scipy import ndimage, stats
import torch


def extract_leaf_mask_floodfill(
    image: Image.Image | np.ndarray,
    color_tol: float = 28.0,
) -> np.ndarray:
    """Extract a boolean foreground leaf mask via border flood-fill.

    Starts from all 4 image borders, estimates the studio background RGB from the
    border median, floods 4-connected pixels within ``color_tol`` (Euclidean RGB
    distance), and fills interior holes so brown/yellow lesions inside the leaf
    are never stripped.

    Returns:
        Boolean ``(H, W)`` array where ``True`` = leaf foreground.
    """
    arr = np.asarray(image.convert("RGB") if isinstance(image, Image.Image) else image, dtype=np.float32)
    h, w, _ = arr.shape
    border_pixels = np.concatenate(
        [arr[0, :, :], arr[-1, :, :], arr[:, 0, :], arr[:, -1, :]], axis=0
    )
    bg_rgb = np.median(border_pixels, axis=0)
    dist = np.linalg.norm(arr - bg_rgb[None, None, :], axis=-1)

    bg_mask = np.zeros((h, w), dtype=bool)
    queue: deque[tuple[int, int]] = deque()

    def _try_enqueue(r: int, c: int) -> None:
        if not bg_mask[r, c] and dist[r, c] <= color_tol:
            bg_mask[r, c] = True
            queue.append((r, c))

    for c in range(w):
        _try_enqueue(0, c)
        _try_enqueue(h - 1, c)
    for r in range(h):
        _try_enqueue(r, 0)
        _try_enqueue(r, w - 1)

    while queue:
        r, c = queue.popleft()
        if r > 0:
            _try_enqueue(r - 1, c)
        if r + 1 < h:
            _try_enqueue(r + 1, c)
        if c > 0:
            _try_enqueue(r, c - 1)
        if c + 1 < w:
            _try_enqueue(r, c + 1)

    fg_mask = ~bg_mask
    # Fill interior holes so lesions inside the leaf boundary are always kept
    fg_mask = ndimage.binary_fill_holes(fg_mask)
    return fg_mask


def compute_mask_iou(pred_mask: np.ndarray, gt_mask: np.ndarray) -> float:
    """Compute binary Intersection-over-Union between two boolean masks."""
    pred = pred_mask.astype(bool)
    gt = gt_mask.astype(bool)
    inter = int(np.logical_and(pred, gt).sum())
    union = int(np.logical_or(pred, gt).sum())
    return 1.0 if union == 0 else float(inter / union)


def _procedural_outdoor_bg(h: int, w: int, rng: random.Random) -> np.ndarray:
    """Generate a natural soil/foliage/bark texture when no external bg_dir is provided."""
    np_rng = np.random.default_rng(rng.randrange(2**31))
    palette = rng.choice(
        [
            (92, 74, 56),   # soil
            (64, 96, 52),   # out-of-focus foliage
            (110, 98, 78),  # dry grass / mulch
            (78, 86, 68),   # shaded ground
        ]
    )
    base = np.zeros((h, w, 3), dtype=np.float32)
    for ch, val in enumerate(palette):
        noise = np_rng.normal(0.0, 26.0, size=(h, w)).astype(np.float32)
        smooth = ndimage.gaussian_filter(noise, sigma=rng.uniform(2.0, 6.0))
        base[:, :, ch] = np.clip(val + smooth * 3.0, 0, 255)
    return base.astype(np.uint8)


def composite_leaf_on_background(
    image: Image.Image,
    p_bg: float = 0.5,
    bg_paths: list[Path] | None = None,
    color_tol: float = 28.0,
    rng: random.Random | None = None,
) -> Image.Image:
    """Composite a studio leaf onto an outdoor background with probability ``p_bg``."""
    r = rng if rng is not None else random
    if r.random() >= p_bg:
        return image

    rgb = image.convert("RGB")
    arr = np.asarray(rgb, dtype=np.uint8)
    h, w, _ = arr.shape
    fg_mask = extract_leaf_mask_floodfill(arr, color_tol=color_tol)

    # Guard against degenerate masks (< 5% or > 98% foreground)
    fg_frac = float(fg_mask.mean())
    if fg_frac < 0.05 or fg_frac > 0.98:
        return rgb

    if bg_paths:
        bg_path = r.choice(bg_paths)
        with Image.open(bg_path) as bg_im:
            bg_arr = np.asarray(bg_im.convert("RGB").resize((w, h)), dtype=np.uint8)
    else:
        bg_arr = _procedural_outdoor_bg(h, w, r if isinstance(r, random.Random) else random.Random())

    # Soften 1px boundary for natural blending
    alpha = ndimage.gaussian_filter(fg_mask.astype(np.float32), sigma=0.8)[..., None]
    blended = np.clip(alpha * arr + (1.0 - alpha) * bg_arr, 0, 255).astype(np.uint8)
    return Image.fromarray(blended)


def wilson_ci(k: int, n: int, z: float = 1.96) -> tuple[float, float]:
    """Exact 95% Wilson score confidence interval for ``k`` successes in ``n`` trials."""
    if n <= 0:
        return (0.0, 0.0)
    p = k / n
    denom = 1.0 + (z * z) / n
    center = (p + (z * z) / (2.0 * n)) / denom
    half = (z * math.sqrt((p * (1.0 - p) + (z * z) / (4.0 * n)) / n)) / denom
    return (max(0.0, center - half), min(1.0, center + half))


def majority_vote_with_softmax_tiebreak(probs_list: list[torch.Tensor]) -> torch.Tensor:
    """Combine multi-seed softmax probabilities ``list[(N, C)]`` into class predictions.

    Uses majority vote across seeds; if all seeds disagree (tie), breaks the tie by
    argmax of the mean softmax probability vector across seeds.
    """
    stacked = torch.stack(probs_list, dim=0)  # (S, N, C)
    seed_preds = stacked.argmax(dim=-1)       # (S, N)
    mean_probs = stacked.mean(dim=0)          # (N, C)
    n_samples = seed_preds.shape[1]
    out = torch.empty(n_samples, dtype=torch.long)

    for i in range(n_samples):
        votes = seed_preds[:, i].tolist()
        counts: dict[int, int] = {}
        for v in votes:
            counts[v] = counts.get(v, 0) + 1
        max_count = max(counts.values())
        winners = [cls for cls, cnt in counts.items() if cnt == max_count]
        if len(winners) == 1:
            out[i] = winners[0]
        else:
            out[i] = int(mean_probs[i].argmax().item())
    return out


def mcnemar_exact_test(
    preds_a: list[int] | np.ndarray,
    preds_b: list[int] | np.ndarray,
    labels: list[int] | np.ndarray,
    alpha: float = 0.05,
) -> dict[str, float | int | bool | str]:
    """Exact two-sided binomial McNemar test on paired per-image predictions."""
    pa = np.asarray(preds_a)
    pb = np.asarray(preds_b)
    y = np.asarray(labels)
    ca = pa == y
    cb = pb == y

    n_a_only = int(np.logical_and(ca, ~cb).sum())
    n_b_only = int(np.logical_and(~ca, cb).sum())
    n_disc = n_a_only + n_b_only
    if n_disc == 0:
        p_val = 1.0
    else:
        p_val = float(stats.binomtest(min(n_a_only, n_b_only), n_disc, p=0.5, alternative="two-sided").pvalue)

    detectable = p_val < alpha
    verdict = "detectable_difference" if detectable else "no_detectable_difference"
    return {
        "n_total": int(len(y)),
        "acc_a": float(ca.mean()),
        "acc_b": float(cb.mean()),
        "n_a_only_correct": n_a_only,
        "n_b_only_correct": n_b_only,
        "n_discordant": n_disc,
        "p_value": p_val,
        "alpha": alpha,
        "detectable": detectable,
        "verdict": verdict,
    }


def evaluate_memorization_audit2(
    synth_to_train_sims: list[float] | np.ndarray,
    heldout_to_train_sims: list[float] | np.ndarray,
) -> dict[str, float | bool | str]:
    """Pre-registered Audit 2 memorization decision rule.

    Flags memorization if ``median(synth -> train 1-NN sim) > p95(heldout -> train 1-NN sim)``.
    """
    s = np.asarray(synth_to_train_sims, dtype=np.float64)
    h = np.asarray(heldout_to_train_sims, dtype=np.float64)
    synth_med = float(np.median(s))
    heldout_p95 = float(np.percentile(h, 95))
    memorized = synth_med > heldout_p95
    return {
        "synth_median_1nn_sim": round(synth_med, 4),
        "heldout_p95_1nn_sim": round(heldout_p95, 4),
        "memorization_flagged": memorized,
        "verdict": "memorization_detected" if memorized else "no_memorization_flagged",
    }
