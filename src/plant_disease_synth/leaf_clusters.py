"""Leaf-disjoint clustering, threshold calibration, and independent split verification.

Three-stage CLI workflow:
  1. ``sample-calibration``: Extract 8-transform (D4: 4 rotations x 2 flips) ResNet-18
     embeddings, cache them, and sample 100 within-class pairs across 5 similarity bands
     (0.85-1.00) with numbered contact sheets for hand-labeling.
  2. ``build-splits``: Compute calibration precision/recall, cluster within each class at
     the calibrated threshold, report cluster-size distribution, clusters per class, and
     old-split leakage rate, then write ``splits_leaf_disjoint.json`` with recomputed
     rare classes.
  3. ``verify-splits``: Independently audit the new split using a different backbone
     (ConvNeXt-Tiny) with D4 transforms and export the top-50 cross-split pairs.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
from typing import Iterable

from PIL import Image, ImageDraw
import torch
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms


CALIBRATION_BANDS: list[tuple[float, float]] = [
    (0.85, 0.90),
    (0.90, 0.93),
    (0.93, 0.95),
    (0.95, 0.97),
    (0.97, 1.0001),
]


def d4_transforms(x: torch.Tensor) -> list[torch.Tensor]:
    """Return all 8 dihedral (D4) views of a ``(B, C, H, W)`` tensor."""
    views: list[torch.Tensor] = []
    for k in range(4):
        rot = torch.rot90(x, k=k, dims=(-2, -1))
        views.append(rot)
        views.append(torch.flip(rot, dims=(-1,)))
    return views


def compute_d4_max_similarity(emb_a: torch.Tensor, emb_b: torch.Tensor) -> torch.Tensor:
    """Compute max cosine similarity across 8 D4 views.

    Args:
        emb_a: L2-normalized tensor of shape ``(N, 8, D)`` (all 8 views of query images).
        emb_b: L2-normalized tensor of shape ``(M, D)`` (canonical view of reference images).
               Since D4 is a group, comparing all 8 views of A against the canonical view of B
               covers all 8 relative orientations between A and B.
    Returns:
        Tensor of shape ``(N, M)`` with max cosine similarity over D4.
    """
    # (N, 8, D) @ (D, M) -> (N, 8, M) -> max over dim=1 -> (N, M)
    sims = torch.einsum("nkd,md->nkm", emb_a, emb_b)
    return sims.max(dim=1).values


def cluster_from_edges(num_items: int, edges: Iterable[tuple[int, int]]) -> list[list[int]]:
    """Connected-component clustering via union-find."""
    parent = list(range(num_items))

    def find(i: int) -> int:
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    for u, v in edges:
        ru, rv = find(u), find(v)
        if ru != rv:
            parent[ru] = rv

    groups: dict[int, list[int]] = defaultdict(list)
    for i in range(num_items):
        groups[find(i)].append(i)
    return list(groups.values())


def compute_calibration_metrics(
    labeled_pairs: list[dict], threshold: float
) -> dict[str, float | int]:
    """Compute precision and recall at ``threshold`` on hand-labeled pairs."""
    tp = fp = fn = tn = 0
    for row in labeled_pairs:
        label = row.get("same_leaf")
        if label is None:
            continue
        pred = float(row["sim"]) >= threshold
        truth = bool(label)
        if pred and truth:
            tp += 1
        elif pred and not truth:
            fp += 1
        elif not pred and truth:
            fn += 1
        else:
            tn += 1
    precision = tp / (tp + fp) if (tp + fp) > 0 else 0.0
    recall = tp / (tp + fn) if (tp + fn) > 0 else 0.0
    return {
        "threshold": threshold,
        "n_labeled": tp + fp + fn + tn,
        "tp": tp,
        "fp": fp,
        "fn": fn,
        "tn": tn,
        "precision": round(precision, 4),
        "recall": round(recall, 4),
    }


def compute_old_split_leakage_rate(
    old_splits: dict, path_to_cluster: dict[str, str]
) -> dict[str, float | int]:
    """Fraction of old test images whose leaf cluster also appears in old train."""
    train_clusters = {
        path_to_cluster[r["path"]]
        for r in old_splits["splits"]["train"]
        if r["path"] in path_to_cluster
    }
    test_recs = old_splits["splits"]["test"]
    leaked = sum(
        1
        for r in test_recs
        if r["path"] in path_to_cluster and path_to_cluster[r["path"]] in train_clusters
    )
    total = len(test_recs)
    return {
        "old_test_total": total,
        "old_test_leaked_to_train": leaked,
        "old_leakage_rate": round(leaked / total, 4) if total > 0 else 0.0,
    }


def split_clusters_stratified(
    clusters_by_class: dict[int, list[list[dict]]],
    train_ratio: float = 0.80,
    val_ratio: float = 0.10,
    seed: int = 42,
) -> dict[str, list[dict]]:
    """Assign entire leaf clusters to train/val/test within each class."""
    rng = random.Random(seed)
    splits: dict[str, list[dict]] = {"train": [], "val": [], "test": []}

    for cid in sorted(clusters_by_class):
        clusters = [list(c) for c in clusters_by_class[cid]]
        rng.shuffle(clusters)
        n = len(clusters)
        if n < 3:
            splits["train"].extend(item for c in clusters for item in c)
            continue
        n_test = max(1, round(n * (1.0 - train_ratio - val_ratio)))
        n_val = max(1, round(n * val_ratio))
        n_train = max(1, n - n_val - n_test)
        for c in clusters[:n_train]:
            splits["train"].extend(c)
        for c in clusters[n_train : n_train + n_val]:
            splits["val"].extend(c)
        for c in clusters[n_train + n_val :]:
            splits["test"].extend(c)
    return splits


class _PathDataset(Dataset):
    def __init__(self, image_root: Path, records: list[dict]) -> None:
        self.image_root = image_root
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize(mean=[0.485, 0.456, 0.406], std=[0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        with Image.open(self.image_root / rec["path"]) as im:
            x = self.tf(im.convert("RGB"))
        return x, int(rec["label"])


def _build_backbone(name: str, device: torch.device) -> torch.nn.Module:
    if name == "resnet18":
        model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
        model.fc = torch.nn.Identity()
    elif name == "convnext_tiny":
        model = models.convnext_tiny(weights=models.ConvNeXt_Tiny_Weights.DEFAULT)
        model.classifier[2] = torch.nn.Identity()
    elif name == "vit_b_16":
        model = models.vit_b_16(weights=models.ViT_B_16_Weights.DEFAULT)
        model.heads = torch.nn.Identity()
    else:
        raise ValueError(f"Unsupported backbone: {name}")
    return model.to(device).eval()


@torch.no_grad()
def extract_d4_embeddings(
    image_root: Path,
    records: list[dict],
    backbone_name: str,
    batch_size: int,
    device: torch.device,
) -> tuple[torch.Tensor, torch.Tensor]:
    """Extract L2-normalized D4 embeddings of shape ``(N, 8, D)`` in fp16."""
    model = _build_backbone(backbone_name, device)
    loader = DataLoader(_PathDataset(image_root, records), batch_size=batch_size, num_workers=2)
    all_embs: list[torch.Tensor] = []
    all_lbls: list[torch.Tensor] = []

    for step, (x, y) in enumerate(loader):
        x = x.to(device, non_blocking=True)
        views = d4_transforms(x)  # 8 x (B, C, H, W)
        view_embs = []
        for v in views:
            feat = model(v)
            feat = torch.nn.functional.normalize(feat.float(), dim=1)
            view_embs.append(feat.half().cpu())
        all_embs.append(torch.stack(view_embs, dim=1))  # (B, 8, D)
        all_lbls.append(y)
        if (step + 1) % 50 == 0 or (step + 1) == len(loader):
            print(f"[{backbone_name}] batch {step + 1}/{len(loader)}", flush=True)

    return torch.cat(all_embs, dim=0), torch.cat(all_lbls, dim=0)


def _save_pair_sheet(
    image_root: Path, pairs: list[dict], out_path: Path, tile: int = 224
) -> None:
    if not pairs:
        return
    grid = Image.new("RGB", (tile * 2, tile * len(pairs)), (255, 255, 255))
    draw = ImageDraw.Draw(grid)
    for idx, p in enumerate(pairs):
        im_a = Image.open(image_root / p["path_a"]).convert("RGB").resize((tile, tile))
        im_b = Image.open(image_root / p["path_b"]).convert("RGB").resize((tile, tile))
        grid.paste(im_a, (0, idx * tile))
        grid.paste(im_b, (tile, idx * tile))
        draw.rectangle([0, idx * tile, 260, idx * tile + 20], fill=(0, 0, 0))
        label = f"#{p.get('pair_id', idx)} sim={p['sim']:.4f}"
        draw.text((4, idx * tile + 4), label, fill=(255, 255, 0))
    out_path.parent.mkdir(parents=True, exist_ok=True)
    grid.save(out_path)


def cmd_sample_calibration(args: argparse.Namespace) -> None:
    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    all_recs = splits["splits"]["train"] + splits["splits"]["val"] + splits["splits"]["test"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    embs, lbls = extract_d4_embeddings(
        args.image_root, all_recs, args.backbone, args.batch_size, device
    )
    args.out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(
        {"embeddings": embs, "labels": lbls, "records": all_recs},
        args.out_dir / f"d4_{args.backbone}.pt",
    )

    rng = random.Random(args.seed)
    band_buckets: list[list[dict]] = [[] for _ in CALIBRATION_BANDS]

    for cid in range(splits["num_classes"]):
        idx = (lbls == cid).nonzero(as_tuple=True)[0]
        if len(idx) < 2:
            continue
        e_d4 = embs[idx].to(device, dtype=torch.float32)  # (N, 8, D)
        e_canon = e_d4[:, 0, :]  # (N, D)
        # Compute in chunks to stay memory-safe on T4
        n = len(idx)
        for start in range(0, n, 512):
            end = min(n, start + 512)
            sims = compute_d4_max_similarity(e_d4[start:end], e_canon)
            for i_local in range(end - start):
                i_global = start + i_local
                row = sims[i_local]
                row[: i_global + 1] = -1.0  # upper triangle only
                for b_idx, (lo, hi) in enumerate(CALIBRATION_BANDS):
                    hits = ((row >= lo) & (row < hi)).nonzero(as_tuple=True)[0]
                    if len(hits) > 0:
                        j_global = int(hits[rng.randrange(len(hits))].item())
                        band_buckets[b_idx].append(
                            {
                                "band": f"[{lo:.2f}, {min(hi, 1.0):.2f})",
                                "sim": round(float(row[j_global].item()), 4),
                                "class_id": cid,
                                "path_a": all_recs[int(idx[i_global])]["path"],
                                "path_b": all_recs[int(idx[j_global])]["path"],
                                "same_leaf": None,
                            }
                        )

    sampled: list[dict] = []
    pair_id = 0
    for b_idx, bucket in enumerate(band_buckets):
        rng.shuffle(bucket)
        chosen = bucket[: args.per_band]
        for row in chosen:
            row["pair_id"] = pair_id
            pair_id += 1
        sampled.extend(chosen)
        _save_pair_sheet(args.image_root, chosen, args.out_dir / f"calibration_band_{b_idx}.png")
        print(f"Band {b_idx} {CALIBRATION_BANDS[b_idx]}: pool={len(bucket)}, sampled={len(chosen)}", flush=True)

    (args.out_dir / "calibration_pairs.json").write_text(
        json.dumps(sampled, indent=2), encoding="utf-8"
    )
    print(f"Saved {len(sampled)} calibration pairs to {args.out_dir}", flush=True)


def cmd_build_splits(args: argparse.Namespace) -> None:
    old_splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    cache = torch.load(args.embeddings_pt, map_location="cpu", weights_only=False)
    embs: torch.Tensor = cache["embeddings"]
    lbls: torch.Tensor = cache["labels"]
    all_recs: list[dict] = cache["records"]
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    cal_metrics = None
    if args.calibration_json and args.calibration_json.exists():
        cal_pairs = json.loads(args.calibration_json.read_text(encoding="utf-8"))
        cal_metrics = compute_calibration_metrics(cal_pairs, args.threshold)
        print("Calibration metrics:", json.dumps(cal_metrics), flush=True)

    embs2: torch.Tensor | None = None
    if args.embeddings_pt_2 is not None and args.threshold_2 is not None:
        cache2 = torch.load(args.embeddings_pt_2, map_location="cpu", weights_only=False)
        embs2 = cache2["embeddings"]

    clusters_by_class: dict[int, list[list[dict]]] = {}
    path_to_cluster: dict[str, str] = {}
    all_cluster_sizes: list[int] = []
    clusters_per_class: dict[str, int] = {}
    class_names = old_splits["class_names"]

    for cid in range(old_splits["num_classes"]):
        idx = (lbls == cid).nonzero(as_tuple=True)[0]
        n = len(idx)
        e_d4 = embs[idx].to(device, dtype=torch.float32)
        e_canon = e_d4[:, 0, :]
        edges_set: set[tuple[int, int]] = set()
        for start in range(0, n, 512):
            end = min(n, start + 512)
            sims = compute_d4_max_similarity(e_d4[start:end], e_canon)
            rows, cols = (sims >= args.threshold).nonzero(as_tuple=True)
            for r_loc, c_glob in zip(rows.tolist(), cols.tolist()):
                r_glob = start + r_loc
                if c_glob > r_glob:
                    edges_set.add((r_glob, c_glob))
        if embs2 is not None and args.threshold_2 is not None:
            e2_d4 = embs2[idx].to(device, dtype=torch.float32)
            e2_canon = e2_d4[:, 0, :]
            for start in range(0, n, 512):
                end = min(n, start + 512)
                sims2 = compute_d4_max_similarity(e2_d4[start:end], e2_canon)
                rows, cols = (sims2 >= args.threshold_2).nonzero(as_tuple=True)
                for r_loc, c_glob in zip(rows.tolist(), cols.tolist()):
                    r_glob = start + r_loc
                    if c_glob > r_glob:
                        edges_set.add((r_glob, c_glob))
        groups = cluster_from_edges(n, edges_set)
        clusters_per_class[class_names[cid]] = len(groups)
        class_clusters: list[list[dict]] = []
        for g_idx, members in enumerate(groups):
            cluster_key = f"{cid}_{g_idx}"
            recs = [all_recs[int(idx[m])] for m in members]
            for rec in recs:
                path_to_cluster[rec["path"]] = cluster_key
            all_cluster_sizes.append(len(recs))
            class_clusters.append(recs)
        clusters_by_class[cid] = class_clusters

    sizes_t = torch.tensor(all_cluster_sizes, dtype=torch.float32)
    cluster_stats = {
        "total_clusters": len(all_cluster_sizes),
        "min_size": int(sizes_t.min().item()),
        "median_size": float(sizes_t.median().item()),
        "p95_size": float(sizes_t.quantile(0.95).item()),
        "max_size": int(sizes_t.max().item()),
        "singletons": int((sizes_t == 1).sum().item()),
    }
    leakage = compute_old_split_leakage_rate(old_splits, path_to_cluster)
    new_splits_map = split_clusters_stratified(clusters_by_class, seed=args.seed)

    train_counts: dict[int, int] = defaultdict(int)
    for r in new_splits_map["train"]:
        train_counts[int(r["label"])] += 1
    rare_classes = [
        class_names[cid] for cid in range(old_splits["num_classes"]) if train_counts[cid] < 500
    ]

    output = {
        **old_splits,
        "split_method": f"d4_resnet18_clusters_ge_{args.threshold:.4f}",
        "calibration_metrics": cal_metrics,
        "cluster_stats": cluster_stats,
        "clusters_per_class": clusters_per_class,
        "old_split_leakage": leakage,
        "rare_classes": rare_classes,
        "splits": new_splits_map,
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(output, indent=2), encoding="utf-8")
    print("Cluster stats:", json.dumps(cluster_stats, indent=2), flush=True)
    print("Old-split leakage:", json.dumps(leakage, indent=2), flush=True)
    print(f"Recomputed rare classes ({len(rare_classes)}):", rare_classes, flush=True)


def cmd_verify_splits(args: argparse.Namespace) -> None:
    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_recs = splits["splits"]["train"]
    test_recs = splits["splits"]["test"]

    tr_emb, tr_lbl = extract_d4_embeddings(
        args.image_root, train_recs, args.backbone, args.batch_size, device
    )
    te_emb, te_lbl = extract_d4_embeddings(
        args.image_root, test_recs, args.backbone, args.batch_size, device
    )

    max_sims: list[float] = []
    all_1nn: list[dict] = []
    for cid in range(splits["num_classes"]):
        tr_idx = (tr_lbl == cid).nonzero(as_tuple=True)[0]
        te_idx = (te_lbl == cid).nonzero(as_tuple=True)[0]
        if len(tr_idx) == 0 or len(te_idx) == 0:
            continue
        sims = compute_d4_max_similarity(
            te_emb[te_idx].to(device, dtype=torch.float32),
            tr_emb[tr_idx, 0, :].to(device, dtype=torch.float32),
        )
        best_s, best_j = sims.max(dim=1)
        for i_loc, (s_val, j_loc) in enumerate(zip(best_s.tolist(), best_j.tolist())):
            max_sims.append(s_val)
            all_1nn.append(
                {
                    "sim": round(s_val, 4),
                    "path_a": test_recs[int(te_idx[i_loc])]["path"],
                    "path_b": train_recs[int(tr_idx[j_loc])]["path"],
                }
            )

    all_1nn.sort(key=lambda x: -x["sim"])
    top50 = all_1nn[:50]
    for idx, row in enumerate(top50):
        row["pair_id"] = idx

    rng = random.Random(42)
    verify_bands = [(0.88, 0.92), (0.92, 0.95), (0.95, 1.0001)]
    band_counts: dict[str, int] = {}
    args.out_dir.mkdir(parents=True, exist_ok=True)
    for b_idx, (lo, hi) in enumerate(verify_bands):
        in_band = [p for p in all_1nn if lo <= p["sim"] < hi]
        band_counts[f"[{lo:.2f}, {min(hi, 1.0):.2f})"] = len(in_band)
        rng.shuffle(in_band)
        sample = in_band[:20]
        for idx, row in enumerate(sample):
            row["pair_id"] = idx
        _save_pair_sheet(args.image_root, sample, args.out_dir / f"verify_band_{b_idx}.png")

    sims_t = torch.tensor(max_sims)
    report = {
        "verifier_backbone": f"{args.backbone}_d4",
        "num_test_checked": len(max_sims),
        "median_1nn_sim": float(sims_t.median().item()),
        "p95_1nn_sim": float(sims_t.quantile(0.95).item()),
        "max_1nn_sim": float(sims_t.max().item()),
        "band_counts": band_counts,
        "top50_pairs": top50,
    }
    (args.out_dir / "verify_report.json").write_text(json.dumps(report, indent=2), encoding="utf-8")
    _save_pair_sheet(args.image_root, top50, args.out_dir / "verify_top50_pairs.png")
    print(json.dumps({k: v for k, v in report.items() if k != "top50_pairs"}, indent=2), flush=True)


def main() -> None:
    parser = argparse.ArgumentParser(description="Leaf-disjoint clustering & audit CLI.")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p1 = sub.add_parser("sample-calibration")
    p1.add_argument("--image-root", type=Path, required=True)
    p1.add_argument("--splits-json", type=Path, required=True)
    p1.add_argument("--out-dir", type=Path, required=True)
    p1.add_argument("--backbone", type=str, default="resnet18", choices=["resnet18", "convnext_tiny", "vit_b_16"])
    p1.add_argument("--per-band", type=int, default=20)
    p1.add_argument("--batch-size", type=int, default=64)
    p1.add_argument("--seed", type=int, default=42)

    p2 = sub.add_parser("build-splits")
    p2.add_argument("--splits-json", type=Path, required=True)
    p2.add_argument("--embeddings-pt", type=Path, required=True)
    p2.add_argument("--threshold", type=float, required=True)
    p2.add_argument("--embeddings-pt-2", type=Path, default=None)
    p2.add_argument("--threshold-2", type=float, default=None)
    p2.add_argument("--output-json", type=Path, required=True)
    p2.add_argument("--calibration-json", type=Path, default=None)
    p2.add_argument("--seed", type=int, default=42)

    p3 = sub.add_parser("verify-splits")
    p3.add_argument("--image-root", type=Path, required=True)
    p3.add_argument("--splits-json", type=Path, required=True)
    p3.add_argument("--out-dir", type=Path, required=True)
    p3.add_argument("--backbone", type=str, default="vit_b_16", choices=["convnext_tiny", "vit_b_16"])
    p3.add_argument("--batch-size", type=int, default=64)

    args = parser.parse_args()
    if args.cmd == "sample-calibration":
        cmd_sample_calibration(args)
    elif args.cmd == "build-splits":
        cmd_build_splits(args)
    elif args.cmd == "verify-splits":
        cmd_verify_splits(args)


if __name__ == "__main__":
    main()
