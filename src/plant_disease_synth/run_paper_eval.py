"""Final Paper #1 evaluation runner: Audit 2 (memorization), Experiment A (NFE + KID),
and 2x2 Factorial (c, f0, d, f, e) on PlantVillage Full/Clean Test & PlantDoc.
"""

from __future__ import annotations

import argparse
from collections import defaultdict
import json
from pathlib import Path
import random
import time
from typing import Any

import numpy as np
from PIL import Image
from sklearn.metrics import accuracy_score
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset
from torchvision import models, transforms
import yaml

from plant_disease_synth.bg_augment import (
    composite_leaf_on_background,
    evaluate_memorization_audit2,
    majority_vote_with_softmax_tiebreak,
    mcnemar_exact_test,
    wilson_ci,
)
from plant_disease_synth.classifier_utility import (
    build_classifier,
    compute_rare_macro_f1,
    summarize_multi_seed_metrics,
)
from plant_disease_synth.dataset import normalize_class_name
from plant_disease_synth.flow import sample_flow_euler
from plant_disease_synth.run_gate5 import _generate_rare_synth_pool
from plant_disease_synth.train import WarmupEMA, build_dit_from_cfg, load_checkpoint
from plant_disease_synth.vae import FrozenVAE

IMAGENET_MEAN = [0.485, 0.456, 0.406]
IMAGENET_STD = [0.229, 0.224, 0.225]


def compute_polynomial_kid(feat_real: np.ndarray, feat_fake: np.ndarray) -> float:
    """Unbiased polynomial-kernel KID (degree=3, Bińkowski et al. 2018)."""
    x = feat_real.astype(np.float64)
    y = feat_fake.astype(np.float64)
    d = float(x.shape[1])
    k_xx = ((x @ x.T) / d + 1.0) ** 3
    k_yy = ((y @ y.T) / d + 1.0) ** 3
    k_xy = ((x @ y.T) / d + 1.0) ** 3
    m, n = len(x), len(y)
    sum_xx = (k_xx.sum() - np.trace(k_xx)) / (m * (m - 1))
    sum_yy = (k_yy.sum() - np.trace(k_yy)) / (n * (n - 1))
    sum_xy = k_xy.mean()
    return float(sum_xx + sum_yy - 2.0 * sum_xy)


def build_matched_real_oversample(
    train_items: list[tuple[Path, int]],
    rare_ids: set[int],
    target_per_rare_class: int,
    seed: int = 42,
) -> list[tuple[Path, int]]:
    """Oversample real rare-class images to match exact count of synthetic top-up."""
    rng = random.Random(seed)
    by_cls: dict[int, list[tuple[Path, int]]] = defaultdict(list)
    for p, lbl in train_items:
        by_cls[lbl].append((p, lbl))

    extra: list[tuple[Path, int]] = []
    for cid in sorted(rare_ids):
        pool = by_cls[cid]
        needed = max(0, target_per_rare_class - len(pool))
        if needed > 0 and pool:
            extra.extend(rng.choices(pool, k=needed))
    return train_items + extra


class _BgAugDataset(Dataset):
    def __init__(
        self,
        items: list[tuple[Path, int]],
        augment: bool = False,
        p_bg: float = 0.0,
        seed: int = 42,
    ) -> None:
        self.items = items
        self.p_bg = p_bg
        self.rng = random.Random(seed)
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
        with Image.open(path) as im:
            img = im.convert("RGB")
        if self.p_bg > 0.0:
            img = composite_leaf_on_background(img, p_bg=self.p_bg, rng=self.rng)
        return self.tf(img), label


@torch.no_grad()
def _extract_resnet_feats(
    items: list[tuple[Path, int]], device: torch.device, batch_size: int = 128
) -> tuple[torch.Tensor, torch.Tensor]:
    model = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    model.fc = nn.Identity()
    model = model.to(device).eval()
    loader = DataLoader(_BgAugDataset(items, augment=False), batch_size=batch_size, num_workers=2)
    feats, lbls = [], []
    for x, y in loader:
        f = torch.nn.functional.normalize(model(x.to(device)).float(), dim=1)
        feats.append(f.cpu())
        lbls.append(y)
    return torch.cat(feats, dim=0), torch.cat(lbls, dim=0)


def run_audit2_memorization(
    train_items: list[tuple[Path, int]],
    test_items: list[tuple[Path, int]],
    synth_items: list[tuple[Path, int]],
    rare_ids: set[int],
    device: torch.device,
) -> dict[str, Any]:
    tr_rare = [(p, y) for p, y in train_items if y in rare_ids]
    te_rare = [(p, y) for p, y in test_items if y in rare_ids]
    tr_f, tr_y = _extract_resnet_feats(tr_rare, device)
    te_f, te_y = _extract_resnet_feats(te_rare, device)
    sy_f, sy_y = _extract_resnet_feats(synth_items, device)

    synth_sims: list[float] = []
    heldout_sims: list[float] = []
    for cid in sorted(rare_ids):
        tr_c = tr_f[tr_y == cid]
        te_c = te_f[te_y == cid]
        sy_c = sy_f[sy_y == cid]
        if len(tr_c) == 0:
            continue
        if len(sy_c) > 0:
            synth_sims.extend((sy_c @ tr_c.T).max(dim=1).values.tolist())
        if len(te_c) > 0:
            heldout_sims.extend((te_c @ tr_c.T).max(dim=1).values.tolist())
    return evaluate_memorization_audit2(synth_sims, heldout_sims)


@torch.no_grad()
def run_experiment_a_nfe_kid(
    splits: dict[str, Any],
    image_root: Path,
    dit_cfg_path: Path,
    dit_ckpt: Path,
    device: torch.device,
    n_samples: int = 512,
    batch_size: int = 16,
) -> dict[str, Any]:
    cfg = yaml.safe_load(dit_cfg_path.read_text(encoding="utf-8"))
    model = build_dit_from_cfg(cfg).to(device)
    ema = WarmupEMA(model, max_decay=cfg["train"]["ema_decay"])
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    load_checkpoint(dit_ckpt, model, ema, opt, scaler=None)
    ema.apply_to(model)
    model.eval()
    vae = FrozenVAE.from_pretrained(device=device)

    resnet = models.resnet18(weights=models.ResNet18_Weights.DEFAULT)
    resnet.fc = nn.Identity()
    resnet = resnet.to(device).eval()
    norm = transforms.Normalize(IMAGENET_MEAN, IMAGENET_STD)

    # Leaf-disjoint val reference features
    val_recs = splits["splits"]["val"][:n_samples]
    val_items = [(image_root / r["path"], int(r["label"])) for r in val_recs]
    real_feats, _ = _extract_resnet_feats(val_items, device)
    real_np = real_feats.numpy()

    results: dict[str, Any] = {}
    num_classes = int(splits["num_classes"])
    for nfe in [5, 10, 25]:
        torch.manual_seed(42)
        t0 = time.perf_counter()
        fake_feats: list[torch.Tensor] = []
        remaining = n_samples
        while remaining > 0:
            bs = min(batch_size, remaining)
            y = torch.randint(0, num_classes, (bs,), device=device)
            z = sample_flow_euler(
                model=model,
                shape=(bs, 4, 32, 32),
                y=y,
                num_steps=nfe,
                cfg_scale=3.0,
                device=device,
            )
            imgs = vae.decode(z).clamp(-1.0, 1.0)
            imgs = (imgs + 1.0) * 0.5  # [0, 1]
            imgs = torch.nn.functional.interpolate(imgs, size=(224, 224), mode="bilinear", align_corners=False)
            f = torch.nn.functional.normalize(resnet(norm(imgs)).float(), dim=1)
            fake_feats.append(f.cpu())
            remaining -= bs
        dt = time.perf_counter() - t0
        fake_np = torch.cat(fake_feats, dim=0).numpy()
        results[f"nfe_{nfe}"] = {
            "n_samples": n_samples,
            "img_per_sec": round(n_samples / dt, 2),
            "kid_resnet18": round(compute_polynomial_kid(real_np, fake_np), 6),
        }
        print(f"[Exp A] NFE={nfe}: {results[f'nfe_{nfe}']}", flush=True)
    return results


def _train_and_predict(
    train_items: list[tuple[Path, int]],
    eval_loaders: dict[str, DataLoader],
    num_classes: int,
    p_bg: float,
    epochs: int,
    batch_size: int,
    seed: int,
    device: torch.device,
) -> dict[str, tuple[torch.Tensor, list[int]]]:
    torch.manual_seed(seed)
    random.seed(seed)
    model = build_classifier(num_classes=num_classes, pretrained=True).to(device)
    opt = torch.optim.AdamW(model.parameters(), lr=3e-4, weight_decay=1e-4)
    crit = nn.CrossEntropyLoss()
    train_loader = DataLoader(
        _BgAugDataset(train_items, augment=True, p_bg=p_bg, seed=seed),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=True,
    )
    model.train()
    for _ in range(epochs):
        for x, y in train_loader:
            x, y = x.to(device, non_blocking=True), y.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            crit(model(x), y).backward()
            opt.step()

    model.eval()
    outputs: dict[str, tuple[torch.Tensor, list[int]]] = {}
    with torch.no_grad():
        for name, loader in eval_loaders.items():
            probs_list, y_true = [], []
            for x, y in loader:
                logits = model(x.to(device, non_blocking=True))
                probs_list.append(torch.softmax(logits, dim=-1).cpu())
                y_true.extend(y.tolist())
            outputs[name] = (torch.cat(probs_list, dim=0), y_true)
    return outputs


def _load_plantdoc_items(plantdoc_root: Path, class_names: list[str]) -> list[tuple[Path, int]]:
    pv_norm = {normalize_class_name(c): i for i, c in enumerate(class_names)}
    items: list[tuple[Path, int]] = []
    if not plantdoc_root.exists():
        return items
    for cls_dir in sorted(plantdoc_root.iterdir()):
        if not cls_dir.is_dir():
            continue
        norm = normalize_class_name(cls_dir.name)
        if norm in pv_norm:
            cid = pv_norm[norm]
            for p in sorted(cls_dir.iterdir()):
                if p.suffix.lower() in {".jpg", ".jpeg", ".png"}:
                    items.append((p, cid))
    return items


def main() -> None:
    parser = argparse.ArgumentParser(description="Final Paper #1 evaluation suite.")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--dit-config", type=Path, required=True)
    parser.add_argument("--dit-ckpt", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--plantdoc-test", type=Path, default=None)
    parser.add_argument("--vit-verify-json", type=Path, default=None)
    parser.add_argument("--epochs", type=int, default=8)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--seeds", type=int, nargs="+", default=[42, 1337, 2024])
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    class_names: list[str] = splits["class_names"]
    rare_ids = {class_names.index(c) for c in splits["rare_classes"]}
    train_items = [(args.image_root / r["path"], int(r["label"])) for r in splits["splits"]["train"]]
    test_items = [(args.image_root / r["path"], int(r["label"])) for r in splits["splits"]["test"]]

    # Recompute train_counts from locked split if missing
    if "train_counts" not in splits:
        counts: dict[str, int] = defaultdict(int)
        for _, y in train_items:
            counts[class_names[y]] += 1
        splits["train_counts"] = dict(counts)

    report_path = args.work_dir / "paper1_final_report.json"
    report: dict[str, Any] = json.loads(report_path.read_text()) if report_path.exists() else {}

    # 1. Generate synthetic rare pool + Audit 2
    synth_items = _generate_rare_synth_pool(
        splits=splits,
        dit_cfg_path=args.dit_config,
        dit_ckpt=args.dit_ckpt,
        synth_dir=args.work_dir / "synth_rare_pool_100k",
        target_per_rare_class=500,
        batch_size=16,
        device=device,
    )
    if "audit2_memorization" not in report:
        report["audit2_memorization"] = run_audit2_memorization(
            train_items, test_items, synth_items, rare_ids, device
        )
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("Audit 2:", json.dumps(report["audit2_memorization"], indent=2), flush=True)

    # 2. Experiment A (NFE = 5, 10, 25 + leaf-disjoint KID)
    if "experiment_a_nfe_kid" not in report:
        report["experiment_a_nfe_kid"] = run_experiment_a_nfe_kid(
            splits, args.image_root, args.dit_config, args.dit_ckpt, device
        )
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")

    # 3. Build eval loaders (PV Full, PV Clean ViT<0.92, PlantDoc)
    eval_loaders: dict[str, DataLoader] = {
        "pv_full": DataLoader(_BgAugDataset(test_items, augment=False), batch_size=128, num_workers=2)
    }
    if args.vit_verify_json and args.vit_verify_json.exists():
        vit_rep = json.loads(args.vit_verify_json.read_text(encoding="utf-8"))
        flagged = {p["path_a"] for p in vit_rep.get("top50_pairs", []) if p["sim"] >= 0.92}
        clean_test = [(args.image_root / r["path"], int(r["label"])) for r in splits["splits"]["test"] if r["path"] not in flagged]
        eval_loaders["pv_clean"] = DataLoader(_BgAugDataset(clean_test, augment=False), batch_size=128, num_workers=2)

    plantdoc_items = _load_plantdoc_items(args.plantdoc_test, class_names) if args.plantdoc_test else []
    if plantdoc_items:
        eval_loaders["plantdoc"] = DataLoader(_BgAugDataset(plantdoc_items, augment=False), batch_size=64, num_workers=2)
        report["plantdoc_rare_count"] = sum(1 for _, y in plantdoc_items if y in rare_ids)

    # 4. 2x2 Factorial: (c), (f0), (d), (f), (e)
    real_oversamp = build_matched_real_oversample(train_items, rare_ids, target_per_rare_class=500, seed=42)
    conditions = {
        "c_classic_aug": (train_items, 0.0),
        "f0_real_oversamp": (real_oversamp, 0.0),
        "d_synth_aug": (train_items + synth_items, 0.0),
        "f_real_oversamp_bg": (real_oversamp, 0.5),
        "e_synth_bg": (train_items + synth_items, 0.5),
    }

    factorial: dict[str, Any] = report.get("factorial_2x2", {})
    majority_preds: dict[str, dict[str, tuple[list[int], list[int]]]] = {}

    for cname, (tr_data, p_bg) in conditions.items():
        if cname in factorial:
            print(f"Skipping already completed condition {cname}", flush=True)
            continue
        seed_probs: dict[str, list[torch.Tensor]] = defaultdict(list)
        seed_accs: dict[str, list[float]] = defaultdict(list)
        seed_rare_f1: dict[str, list[float]] = defaultdict(list)
        y_true_map: dict[str, list[int]] = {}

        for seed in args.seeds:
            out = _train_and_predict(
                tr_data, eval_loaders, len(class_names), p_bg, args.epochs, args.batch_size, seed, device
            )
            for ename, (probs, y_true) in out.items():
                preds = probs.argmax(dim=-1).tolist()
                seed_probs[ename].append(probs)
                seed_accs[ename].append(float(accuracy_score(y_true, preds)))
                if ename.startswith("pv"):
                    seed_rare_f1[ename].append(compute_rare_macro_f1(y_true, preds, list(rare_ids)))
                y_true_map[ename] = y_true

        cond_summary: dict[str, Any] = {}
        majority_preds[cname] = {}
        for ename in eval_loaders:
            acc_s = summarize_multi_seed_metrics(seed_accs[ename])
            maj = majority_vote_with_softmax_tiebreak(seed_probs[ename]).tolist()
            majority_preds[cname][ename] = (maj, y_true_map[ename])
            k_corr = sum(int(p == y) for p, y in zip(maj, y_true_map[ename]))
            lo, hi = wilson_ci(k_corr, len(y_true_map[ename]))
            entry: dict[str, Any] = {
                "seed_mean_acc": round(acc_s.mean, 4),
                "seed_ci95_t": round(acc_s.ci95_half_width, 4),
                "maj_vote_acc": round(k_corr / len(y_true_map[ename]), 4),
                "wilson_ci95": [round(lo, 4), round(hi, 4)],
            }
            if ename.startswith("pv"):
                f1_s = summarize_multi_seed_metrics(seed_rare_f1[ename])
                entry["rare_macro_f1_mean"] = round(f1_s.mean, 4)
                entry["rare_macro_f1_ci95_t"] = round(f1_s.ci95_half_width, 4)
            cond_summary[ename] = entry

        factorial[cname] = cond_summary
        report["factorial_2x2"] = factorial
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print(f"[Factorial] {cname}: {json.dumps(cond_summary)}", flush=True)

    # 5. Primary & descriptive exact McNemar tests (when all conditions ran in this session)
    if "e_synth_bg" in majority_preds and "f_real_oversamp_bg" in majority_preds:
        mcnemar_out: dict[str, Any] = {}
        for ename in eval_loaders:
            pa, y = majority_preds["e_synth_bg"][ename]
            pb, _ = majority_preds["f_real_oversamp_bg"][ename]
            mcnemar_out[f"primary_e_vs_f_{ename}"] = mcnemar_exact_test(pa, pb, y)
            if "d_synth_aug" in majority_preds and "f0_real_oversamp" in majority_preds:
                pd, _ = majority_preds["d_synth_aug"][ename]
                pf0, _ = majority_preds["f0_real_oversamp"][ename]
                mcnemar_out[f"desc_d_vs_f0_{ename}"] = mcnemar_exact_test(pd, pf0, y)
        report["mcnemar_tests"] = mcnemar_out
        report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
        print("McNemar tests:", json.dumps(mcnemar_out, indent=2), flush=True)


if __name__ == "__main__":
    main()
