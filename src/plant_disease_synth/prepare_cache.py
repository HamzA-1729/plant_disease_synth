"""Download PlantVillage (or read local folder), build deduplicated splits, and cache fp16 VAE latents."""

from __future__ import annotations

import argparse
from pathlib import Path

import torch
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from plant_disease_synth.dataset import build_stratified_splits
from plant_disease_synth.vae import FrozenVAE, precompute_latent_cache


class _ManifestImageDataset(Dataset):
    def __init__(self, image_root: Path, records: list[dict], image_size: int = 256) -> None:
        self.image_root = image_root
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize((image_size, image_size)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),  # [0,1] -> [-1,1]
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img = Image.open(self.image_root / rec["path"]).convert("RGB")
        return self.tf(img), int(rec["label"])


def main() -> None:
    parser = argparse.ArgumentParser(description="Build PlantVillage splits and fp16 VAE latent cache.")
    parser.add_argument("--image-root", type=Path, required=True, help="Root folder with 38 class subdirs")
    parser.add_argument("--work-dir", type=Path, required=True, help="Persistent dir (e.g. Google Drive)")
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    args.work_dir.mkdir(parents=True, exist_ok=True)
    splits_path = args.work_dir / "splits.json"
    train_cache = args.work_dir / "latents_train.pt"

    if splits_path.exists():
        import json

        manifest = json.loads(splits_path.read_text(encoding="utf-8"))
        print(f"Reusing existing splits at {splits_path} ({manifest['num_classes']} classes)")
    else:
        manifest = build_stratified_splits(
            image_root=args.image_root,
            seed=args.seed,
            output_json=splits_path,
        )
        print(
            f"Saved splits to {splits_path} | classes={manifest['num_classes']} | "
            f"rare(<500)={len(manifest['rare_classes'])} | dups_removed={manifest['duplicates_removed']}"
        )

    if train_cache.exists():
        print(f"Latent cache already exists at {train_cache}; skipping VAE encoding.")
        return

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    vae = FrozenVAE.from_pretrained(device=device)
    train_ds = _ManifestImageDataset(args.image_root, manifest["splits"]["train"])
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=False, num_workers=2)

    precompute_latent_cache(
        vae=vae,
        dataloader=train_loader,
        output_path=train_cache,
        class_names=manifest["class_names"],
        device=device,
    )
    print(f"Saved fp16 latent cache (orig + hflip) to {train_cache}")


if __name__ == "__main__":
    main()
