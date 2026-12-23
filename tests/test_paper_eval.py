"""Unit tests for polynomial KID and matched real-oversampling helpers in run_paper_eval."""

from pathlib import Path

import numpy as np

from plant_disease_synth.run_paper_eval import (
    build_matched_real_oversample,
    compute_polynomial_kid,
)


def test_polynomial_kid_is_near_zero_for_same_distribution_and_positive_for_shifted():
    rng = np.random.default_rng(42)
    x = rng.normal(0.0, 1.0, size=(64, 16))
    y_same = rng.normal(0.0, 1.0, size=(64, 16))
    y_shift = rng.normal(2.0, 1.0, size=(64, 16))

    kid_same = compute_polynomial_kid(x, y_same)
    kid_shift = compute_polynomial_kid(x, y_shift)
    assert abs(kid_same) < 0.2
    assert kid_shift > kid_same + 1.0


def test_build_matched_real_oversample_tops_up_rare_classes_only():
    items = [(Path(f"r_{i}.jpg"), 0) for i in range(10)] + [
        (Path(f"c_{i}.jpg"), 1) for i in range(60)
    ]
    out = build_matched_real_oversample(items, rare_ids={0}, target_per_rare_class=50, seed=42)
    c0 = sum(1 for _, y in out if y == 0)
    c1 = sum(1 for _, y in out if y == 1)
    assert c0 == 50 and c1 == 60
