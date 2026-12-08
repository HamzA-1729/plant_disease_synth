"""Unit tests for leaf-disjoint clustering, D4 similarity, and leakage auditing."""

import torch

from plant_disease_synth.leaf_clusters import (
    cluster_from_edges,
    compute_calibration_metrics,
    compute_d4_max_similarity,
    compute_old_split_leakage_rate,
    d4_transforms,
    split_clusters_stratified,
)


def test_d4_transforms_and_max_similarity():
    x = torch.arange(1 * 1 * 4 * 4, dtype=torch.float32).reshape(1, 1, 4, 4)
    views = d4_transforms(x)
    assert len(views) == 8
    assert all(v.shape == x.shape for v in views)

    # Canonical embedding matches the 5th D4 view of query
    e_b = torch.tensor([[1.0, 0.0, 0.0]])
    e_a = torch.zeros(1, 8, 3)
    e_a[0, :, 1] = 1.0
    e_a[0, 5] = torch.tensor([1.0, 0.0, 0.0])
    sims = compute_d4_max_similarity(e_a, e_b)
    assert abs(float(sims[0, 0].item()) - 1.0) < 1e-6


def test_cluster_from_edges_and_stratified_split_disjointness():
    groups = cluster_from_edges(6, [(0, 1), (1, 2), (3, 4)])
    sizes = sorted(len(g) for g in groups)
    assert sizes == [1, 2, 3]

    clusters_by_class = {
        0: [
            [{"path": f"c0_g{g}_i{i}.jpg", "label": 0} for i in range(2)]
            for g in range(10)
        ]
    }
    splits = split_clusters_stratified(clusters_by_class, seed=42)
    assert len(splits["train"]) + len(splits["val"]) + len(splits["test"]) == 20

    def _cluster_ids(recs: list[dict]) -> set[str]:
        return {r["path"].split("_i")[0] for r in recs}

    tr, va, te = _cluster_ids(splits["train"]), _cluster_ids(splits["val"]), _cluster_ids(splits["test"])
    assert tr.isdisjoint(va) and tr.isdisjoint(te) and va.isdisjoint(te)


def test_calibration_metrics_and_old_leakage_rate():
    pairs = [
        {"sim": 0.99, "same_leaf": True},
        {"sim": 0.96, "same_leaf": True},
        {"sim": 0.94, "same_leaf": False},
        {"sim": 0.90, "same_leaf": True},
    ]
    m = compute_calibration_metrics(pairs, threshold=0.95)
    assert m["tp"] == 2 and m["fp"] == 0 and m["fn"] == 1 and m["tn"] == 1
    assert m["precision"] == 1.0
    assert abs(m["recall"] - 0.6667) < 1e-4

    old_splits = {
        "splits": {
            "train": [{"path": "a.jpg", "label": 0}],
            "test": [{"path": "b.jpg", "label": 0}, {"path": "c.jpg", "label": 0}],
        }
    }
    leak = compute_old_split_leakage_rate(
        old_splits, {"a.jpg": "0_0", "b.jpg": "0_0", "c.jpg": "0_1"}
    )
    assert leak["old_test_leaked_to_train"] == 1
    assert leak["old_leakage_rate"] == 0.5
