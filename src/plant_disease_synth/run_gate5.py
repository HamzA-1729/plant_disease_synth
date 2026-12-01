"""Gate 5: 4-way downstream classifier utility (3 seeds, 95% CIs) on PlantVillage test & PlantDoc."""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score, f1_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from plant_disease_synth.classifier_utility import (
    build_classifier,
    compute_class_weights,
    compute_rare_macro_f1,
    summarize_multi_seed_metrics,
)
from plant_disease_synth.dataset import normalize_class_name
from plant_disease_synth.flow import sample_flow_euler
from plant_disease_synth.train import WarmupEMA, build_dit_from_cfg, load_checkpoint
from plant_disease_synth.vae import FrozenVAE

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


class _PathLabelDataset(Dataset):
    def __init__(self, items: list[tuple[Path, int]], augment: bool = False) -> None:
        self.items = items
        if augment:
            self.tf = transforms.Compose(
                [
                    transforms.RandomResizedCrop(256, scale=(0.8, 1.0)),
                    transforms.RandomHorizontalFlip(p=0.5),
                    transforms.ColorJitter(brightness=0.2, contrast=0.2, saturation=0.2),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )
        else:
            self.tf = transforms.Compose(
                [
                    transforms.Resize((256, 256)),
                    transforms.ToTensor(),
                    transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD),
                ]
            )

    def __len__(self) -> int:
        return len(self.items)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        path, label = self.items[idx]
        img = Image.open(path).convert("RGB")
        return self.tf(img), label


@torch.no_grad()
def _generate_rare_synth_pool(
    splits: dict[str, Any],
    dit_cfg_path: Path,
    dit_ckpt: Path,
    synth_dir: Path,
    target_per_rare_class: int,
    batch_size: int,
    device: torch.device,
) -> list[tuple[Path, int]]:
    """Generate synthetic 256x256 PNGs to top up each rare class (<500) to target_per_rare_class."""
    manifest_path = synth_dir / "manifest.json"
    if manifest_path.exists():
        saved = json.loads(manifest_path.read_text(encoding="utf-8"))
        print(f"Reusing existing synthetic rare-class pool ({len(saved)} images) from {synth_dir}")
        return [(Path(p), int(lbl)) for p, lbl in saved]

    synth_dir.mkdir(parents=True, exist_ok=True)
    class_names: list[str] = splits["class_names"]
    train_counts: dict[str, int] = splits["train_counts"]
    rare_classes: list[str] = splits["rare_classes"]

    plan: list[int] = []
    for cname in rare_classes:
        cid = class_names.index(cname)
        needed = max(0, target_per_rare_class - int(train_counts[cname]))
        plan.extend([cid] * needed)

    print(f"Generating {len(plan)} synthetic rare-class images across {len(rare_classes)} rare classes...", flush=True)
    cfg = yaml.safe_load(dit_cfg_path.read_text(encoding="utf-8"))
    dit = build_dit_from_cfg(cfg, device=device)
    ema = WarmupEMA(dit, max_decay=0.9999)
    load_checkpoint(dit_ckpt, dit, ema, device=device)
    ema.copy_to(dit)
    dit.eval()
    vae = FrozenVAE.from_pretrained(device=device)

    gen = torch.Generator(device=device).manual_seed(12345)
    saved_items: list[list[Any]] = []
    idx_counter = 0

    for start in range(0, len(plan), batch_size):
        chunk = plan[start : start + batch_size]
        y_batch = torch.tensor(chunk, dtype=torch.long, device=device)
        latents = sample_flow_euler(
            dit,
            (len(chunk), 4, 32, 32),
            num_steps=25,
            y=y_batch,
            cfg_scale=2.5,
            null_class_idx=len(class_names),
            device=device,
            generator=gen,
        )
        imgs = ((vae.decode(latents).clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8).cpu()
        for i, cid in enumerate(chunk):
            out_path = synth_dir / f"c{cid:02d}_{idx_counter:05d}.png"
            Image.fromarray(imgs[i].permute(1, 2, 0).numpy(), mode="RGB").save(out_path)
            saved_items.append([str(out_path), int(cid)])
            idx_counter += 1

    manifest_path.write_text(json.dumps(saved_items), encoding="utf-8")
    print(f"Saved {len(saved_items)} synthetic images to {synth_dir}", flush=True)
    return [(Path(p), int(lbl)) for p, lbl in saved_items]


def _load_plantdoc_shared(plantdoc_root: Path, class_names: list[str]) -> list[tuple[Path, int]]:
    """Load PlantDoc test images whose normalized class name matches a PlantVillage class."""
    pv_map = {normalize_class_name(c): i for i, c in enumerate(class_names)}
    exts = {".jpg", ".jpeg", ".png", ".webp"}
    matched: list[tuple[Path, int]] = []
    if not plantdoc_root.exists():
        return matched
    for d in sorted(plantdoc_root.iterdir()):
        if not d.is_dir():
            continue
        norm = normalize_class_name(d.name)
        cid = pv_map.get(norm)
        if cid is None:
            # Try token-overlap fallback (e.g., "Apple rust leaf" -> "apple cedar apple rust")
            tokens = set(norm.split()) - {"leaf", "leaves"}
            for pv_norm, pv_id in pv_map.items():
                if tokens and tokens.issubset(set(pv_norm.split())):
                    cid = pv_id
                    break
        if cid is None:
            continue
        for p in sorted(d.iterdir()):
            if p.suffix.lower() in exts:
                matched.append((p, cid))
    return matched


@torch.no_grad()
def _eval_classifier(
    model: nn.Module,
    loader: DataLoader,
    rare_ids: list[int],
    device: torch.device,
) -> dict[str, float]:
    model.eval()
    y_true, y_pred = [], []
    for imgs, labels in loader:
        preds = model(imgs.to(device, non_blocking=True)).argmax(dim=-1).cpu().tolist()
        y_true.extend(labels.tolist())
        y_pred.extend(preds)
    present_rare = [r for r in rare_ids if r in set(y_true)]
    return {
        "overall_acc": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "rare_macro_f1": compute_rare_macro_f1(y_true, y_pred, present_rare) if present_rare else 0.0,
    }


def _train_one_seed(
    train_items: list[tuple[Path, int]],
    num_classes: int,
    seed: int,
    epochs: int,
    batch_size: int,
    augment: bool,
    class_weighted: bool,
    device: torch.device,
) -> nn.Module:
    torch.manual_seed(seed)
    model = build_classifier(num_classes=num_classes, pretrained=True).to(device)
    ds = _PathLabelDataset(train_items, augment=augment)
    loader = DataLoader(ds, batch_size=batch_size, shuffle=True, num_workers=2, pin_memory=(device.type == "cuda"))

    weights = (
        compute_class_weights([lbl for _, lbl in train_items], num_classes).to(device)
        if class_weighted
        else None
    )
    criterion = nn.CrossEntropyLoss(weight=weights)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)

    model.train()
    for _ in range(epochs):
        for imgs, labels in loader:
            imgs = imgs.to(device, non_blocking=True)
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(model(imgs), labels)
            loss.backward()
            opt.step()
    return model


def main() -> None:
    parser = argparse.ArgumentParser(description="Gate 5: 4-way downstream classifier utility (3 seeds).")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dit-config", type=Path, default=Path("configs/dit_s.yaml"))
    parser.add_argument("--dit-ckpt", type=Path, required=True)
    parser.add_argument("--plantdoc-root", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=3)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--vae-batch-size", type=int, default=16)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2024])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads((args.work_dir / "splits.json").read_text(encoding="utf-8"))
    class_names: list[str] = splits["class_names"]
    rare_ids = [class_names.index(c) for c in splits["rare_classes"]]

    real_train = [(args.image_root / r["path"], int(r["label"])) for r in splits["splits"]["train"]]
    real_test = [(args.image_root / r["path"], int(r["label"])) for r in splits["splits"]["test"]]
    test_loader = DataLoader(_PathLabelDataset(real_test, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=2)

    plantdoc_items = _load_plantdoc_shared(args.plantdoc_root, class_names) if args.plantdoc_root else []
    plantdoc_loader = (
        DataLoader(_PathLabelDataset(plantdoc_items, augment=False), batch_size=args.batch_size, shuffle=False, num_workers=2)
        if plantdoc_items
        else None
    )
    print(f"PlantVillage test={len(real_test)} | PlantDoc shared field test={len(plantdoc_items)}", flush=True)

    synth_items = _generate_rare_synth_pool(
        splits=splits,
        dit_cfg_path=args.dit_config,
        dit_ckpt=args.dit_ckpt,
        synth_dir=args.work_dir / "synth_rare_pool",
        target_per_rare_class=int(splits.get("rare_class_threshold", 500)),
        batch_size=args.vae_batch_size,
        device=device,
    )

    conditions = {
        "a_real_only": (real_train, False, False),
        "b_class_weighted": (real_train, False, True),
        "c_classic_aug": (real_train, True, False),
        "d_classic_aug_plus_synth": (real_train + synth_items, True, False),
    }

    report_path = args.work_dir / "gate5_report.json"
    results: dict[str, Any] = json.loads(report_path.read_text(encoding="utf-8")) if report_path.exists() else {"runs": {}, "summary": {}}

    for cond_name, (items, use_aug, use_weights) in conditions.items():
        results["runs"].setdefault(cond_name, {})
        for seed in args.seeds:
            s_key = str(seed)
            if s_key in results["runs"][cond_name]:
                print(f"[SKIP] {cond_name} seed={seed} already recorded.", flush=True)
                continue
            clf = _train_one_seed(
                items, len(class_names), seed, args.epochs, args.batch_size, use_aug, use_weights, device
            )
            pv_metrics = _eval_classifier(clf, test_loader, rare_ids, device)
            entry: dict[str, Any] = {"plantvillage_test": pv_metrics}
            if plantdoc_loader is not None:
                entry["plantdoc_field"] = _eval_classifier(clf, plantdoc_loader, rare_ids, device)
            results["runs"][cond_name][s_key] = entry
            print(f"[{cond_name} s={seed}] PV_test={pv_metrics} | PlantDoc={entry.get('plantdoc_field')}", flush=True)
            report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

        # Summarize across seeds
        pv_acc = summarize_multi_seed_metrics([results["runs"][cond_name][str(s)]["plantvillage_test"]["overall_acc"] for s in args.seeds])
        pv_rare = summarize_multi_seed_metrics([results["runs"][cond_name][str(s)]["plantvillage_test"]["rare_macro_f1"] for s in args.seeds])
        cond_summary: dict[str, Any] = {
            "pv_overall_acc": f"{pv_acc.mean:.4f} ± {pv_acc.ci95_half_width:.4f}",
            "pv_rare_macro_f1": f"{pv_rare.mean:.4f} ± {pv_rare.ci95_half_width:.4f}",
        }
        if plantdoc_loader is not None:
            pd_acc = summarize_multi_seed_metrics([results["runs"][cond_name][str(s)]["plantdoc_field"]["overall_acc"] for s in args.seeds])
            pd_f1 = summarize_multi_seed_metrics([results["runs"][cond_name][str(s)]["plantdoc_field"]["macro_f1"] for s in args.seeds])
            cond_summary["plantdoc_acc"] = f"{pd_acc.mean:.4f} ± {pd_acc.ci95_half_width:.4f}"
            cond_summary["plantdoc_macro_f1"] = f"{pd_f1.mean:.4f} ± {pd_f1.ci95_half_width:.4f}"
        results["summary"][cond_name] = cond_summary
        report_path.write_text(json.dumps(results, indent=2), encoding="utf-8")

    print("\n=== GATE 5 SUMMARY (3 seeds, 95% CI) ===")
    print(json.dumps(results["summary"], indent=2), flush=True)


if __name__ == "__main__":
    main()
