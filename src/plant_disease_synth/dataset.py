"""PlantVillage dataset splits (deduplicated, stratified) and fp16 latent cache loader."""

from __future__ import annotations

import hashlib
import json
import re
from pathlib import Path
from typing import Any

import torch
from sklearn.model_selection import StratifiedShuffleSplit
from torch.utils.data import Dataset


def normalize_class_name(raw_name: str) -> str:
    """Convert raw folder name (e.g. ``Apple___Cedar_apple_rust``) to clean lowercase prompt text."""
    cleaned = raw_name.replace("___", " ").replace("__", " ").replace("_", " ")
    cleaned = re.sub(r"[^a-zA-Z0-9\s]", " ", cleaned)
    return re.sub(r"\s+", " ", cleaned).strip().lower()


def _sha256_file(path: Path) -> str:
    h = hashlib.sha256()
    with path.open("rb") as f:
        for chunk in iter(lambda: f.read(65536), b""):
            h.update(chunk)
    return h.hexdigest()


def build_stratified_splits(
    image_root: Path,
    val_ratio: float = 0.10,
    test_ratio: float = 0.10,
    rare_class_threshold: int = 500,
    seed: int = 42,
    output_json: Path | None = None,
) -> dict[str, Any]:
    """Scan class folders, remove exact SHA-256 duplicates, and build stratified splits."""
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    class_dirs = sorted([d for d in image_root.iterdir() if d.is_dir()])
    class_names = [d.name for d in class_dirs]
    prompt_map = {normalize_class_name(name): idx for idx, name in enumerate(class_names)}

    seen_hashes: set[str] = set()
    records: list[dict[str, Any]] = []
    duplicates_removed = 0

    for class_idx, class_dir in enumerate(class_dirs):
        for img_path in sorted(class_dir.iterdir()):
            if img_path.suffix.lower() not in exts:
                continue
            digest = _sha256_file(img_path)
            if digest in seen_hashes:
                duplicates_removed += 1
                continue
            seen_hashes.add(digest)
            records.append(
                {
                    "path": str(img_path.relative_to(image_root)),
                    "label": class_idx,
                    "class_name": class_dir.name,
                    "sha256": digest,
                }
            )

    labels = [r["label"] for r in records]
    holdout_ratio = val_ratio + test_ratio
    sss_outer = StratifiedShuffleSplit(n_splits=1, test_size=holdout_ratio, random_state=seed)
    train_idx, holdout_idx = next(sss_outer.split(records, labels))

    holdout_labels = [labels[i] for i in holdout_idx]
    rel_test = test_ratio / holdout_ratio
    sss_inner = StratifiedShuffleSplit(n_splits=1, test_size=rel_test, random_state=seed)
    val_rel, test_rel = next(sss_inner.split(holdout_idx, holdout_labels))
    val_idx = [holdout_idx[i] for i in val_rel]
    test_idx = [holdout_idx[i] for i in test_rel]

    train_counts: dict[int, int] = {i: 0 for i in range(len(class_names))}
    for i in train_idx:
        train_counts[records[i]["label"]] += 1

    rare_classes = [
        class_names[cid] for cid, cnt in train_counts.items() if cnt < rare_class_threshold
    ]

    manifest = {
        "seed": seed,
        "num_classes": len(class_names),
        "class_names": class_names,
        "prompt_to_class_id": prompt_map,
        "duplicates_removed": duplicates_removed,
        "rare_class_threshold": rare_class_threshold,
        "rare_classes": rare_classes,
        "train_counts": {class_names[k]: v for k, v in train_counts.items()},
        "splits": {
            "train": [records[i] for i in train_idx],
            "val": [records[i] for i in val_idx],
            "test": [records[i] for i in test_idx],
        },
    }

    if output_json is not None:
        output_json.parent.mkdir(parents=True, exist_ok=True)
        output_json.write_text(json.dumps(manifest, indent=2), encoding="utf-8")
    return manifest


class LatentCacheDataset(Dataset):
    """Dataset reading pre-encoded ``fp16`` original and flipped VAE latents."""

    def __init__(self, cache_path: Path, random_flip: bool = True) -> None:
        super().__init__()
        data = torch.load(cache_path, map_location="cpu", weights_only=True)
        self.orig_latents: torch.Tensor = data["orig_latents"]
        self.flip_latents: torch.Tensor = data["flip_latents"]
        self.labels: torch.Tensor = data["labels"]
        self.class_names: list[str] = list(data["class_names"])
        self.random_flip = random_flip

    def __len__(self) -> int:
        return int(self.labels.shape[0])

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, torch.Tensor]:
        use_flip = self.random_flip and bool(torch.rand(1).item() < 0.5)
        latent = self.flip_latents[idx] if use_flip else self.orig_latents[idx]
        return latent.float(), self.labels[idx]
