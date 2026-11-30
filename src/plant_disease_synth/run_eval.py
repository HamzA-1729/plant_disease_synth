"""Run Gate 1 (VAE lesion-preservation) and Gate 4 (class-fidelity) on Colab GPU."""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import yaml
from PIL import Image
from sklearn.metrics import accuracy_score
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms

from plant_disease_synth.classifier_utility import (
    build_classifier,
    compute_rare_macro_f1,
    evaluate_class_fidelity,
    evaluate_vae_preservation_gate,
)
from plant_disease_synth.flow import sample_flow_euler
from plant_disease_synth.train import WarmupEMA, build_dit_from_cfg, load_checkpoint
from plant_disease_synth.vae import FrozenVAE

IMAGENET_MEAN = (0.485, 0.456, 0.406)
IMAGENET_STD = (0.229, 0.224, 0.225)


class _SplitImageDataset(Dataset):
    """Loads raw [-1, 1] 256x256 RGB images so both VAE and ResNet-18 share identical inputs."""

    def __init__(self, image_root: Path, records: list[dict]) -> None:
        self.image_root = image_root
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize((256, 256)),
                transforms.ToTensor(),
                transforms.Normalize([0.5, 0.5, 0.5], [0.5, 0.5, 0.5]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img = Image.open(self.image_root / rec["path"]).convert("RGB")
        return self.tf(img), int(rec["label"])


def _to_imagenet_norm(imgs_m1_1: torch.Tensor) -> torch.Tensor:
    """Convert ``[-1, 1]`` RGB tensor to ImageNet-normalized ``[0, 1]`` tensor."""
    x = (imgs_m1_1.clamp(-1.0, 1.0) + 1.0) * 0.5
    mean = torch.tensor(IMAGENET_MEAN, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    std = torch.tensor(IMAGENET_STD, device=x.device, dtype=x.dtype).view(1, 3, 1, 1)
    return (x - mean) / std


def _train_or_load_judge(
    image_root: Path,
    train_records: list[dict],
    num_classes: int,
    judge_ckpt: Path,
    epochs: int,
    batch_size: int,
    device: torch.device,
) -> nn.Module:
    judge = build_classifier(num_classes=num_classes, pretrained=True).to(device)
    if judge_ckpt.exists():
        judge.load_state_dict(torch.load(judge_ckpt, map_location=device, weights_only=True))
        print(f"Loaded existing ResNet-18 judge from {judge_ckpt}")
        return judge

    loader = DataLoader(
        _SplitImageDataset(image_root, train_records),
        batch_size=batch_size,
        shuffle=True,
        num_workers=2,
        pin_memory=(device.type == "cuda"),
    )
    opt = torch.optim.AdamW(judge.parameters(), lr=3e-4, weight_decay=1e-4)
    criterion = nn.CrossEntropyLoss()

    judge.train()
    for ep in range(1, epochs + 1):
        loss_sum = 0.0
        for imgs, labels in loader:
            imgs = _to_imagenet_norm(imgs.to(device, non_blocking=True))
            labels = labels.to(device, non_blocking=True)
            opt.zero_grad(set_to_none=True)
            loss = criterion(judge(imgs), labels)
            loss.backward()
            opt.step()
            loss_sum += float(loss.item())
        print(f"[Judge ResNet-18] epoch {ep}/{epochs} | loss={loss_sum / len(loader):.4f}", flush=True)

    judge_ckpt.parent.mkdir(parents=True, exist_ok=True)
    torch.save(judge.state_dict(), judge_ckpt)
    print(f"Saved ResNet-18 judge to {judge_ckpt}")
    return judge


def main() -> None:
    parser = argparse.ArgumentParser(description="Run Gate 1 (VAE) & Gate 4 (Class-Fidelity).")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--work-dir", type=Path, required=True)
    parser.add_argument("--dit-config", type=Path, default=Path("configs/dit_s.yaml"))
    parser.add_argument("--dit-ckpt", type=Path, required=True)
    parser.add_argument("--judge-epochs", type=int, default=3)
    parser.add_argument("--samples-per-class", type=int, default=8)
    parser.add_argument("--num-steps", type=int, default=25)
    parser.add_argument("--cfg-scale", type=float, default=2.5)
    parser.add_argument("--batch-size", type=int, default=64)
    args = parser.parse_args()

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    splits = json.loads((args.work_dir / "splits.json").read_text(encoding="utf-8"))
    class_names: list[str] = splits["class_names"]
    rare_ids = [class_names.index(c) for c in splits["rare_classes"]]

    judge = _train_or_load_judge(
        image_root=args.image_root,
        train_records=splits["splits"]["train"],
        num_classes=len(class_names),
        judge_ckpt=args.work_dir / "judge_resnet18.pt",
        epochs=args.judge_epochs,
        batch_size=args.batch_size,
        device=device,
    )
    judge.eval()
    vae = FrozenVAE.from_pretrained(device=device)

    # Gate 1: VAE Lesion-Preservation on real val split
    val_loader = DataLoader(
        _SplitImageDataset(args.image_root, splits["splits"]["val"]),
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=2,
    )
    y_true, preds_raw, preds_recon = [], [], []
    with torch.no_grad():
        for imgs, labels in val_loader:
            imgs = imgs.to(device)
            y_true.extend(labels.tolist())
            preds_raw.extend(judge(_to_imagenet_norm(imgs)).argmax(dim=-1).cpu().tolist())
            recon = vae.decode(vae.encode(imgs, sample=False))
            preds_recon.extend(judge(_to_imagenet_norm(recon)).argmax(dim=-1).cpu().tolist())

    acc_raw = float(accuracy_score(y_true, preds_raw))
    acc_recon = float(accuracy_score(y_true, preds_recon))
    rare_f1_raw = compute_rare_macro_f1(y_true, preds_raw, rare_ids)
    rare_f1_recon = compute_rare_macro_f1(y_true, preds_recon, rare_ids)
    gate1 = evaluate_vae_preservation_gate(acc_raw, acc_recon, rare_f1_raw, rare_f1_recon)
    print(
        f"[GATE 1 - VAE] passed={gate1.passed} | raw_acc={acc_raw:.4f} -> recon_acc={acc_recon:.4f} "
        f"(drop={gate1.overall_drop_pp:.2f}pp) | rare_f1: {rare_f1_raw:.4f} -> {rare_f1_recon:.4f} "
        f"(drop={gate1.rare_f1_drop_pp:.2f}pp)",
        flush=True,
    )

    # Gate 4: Class-Fidelity on DiT-S/2 generated images
    cfg = yaml.safe_load(args.dit_config.read_text(encoding="utf-8"))
    dit = build_dit_from_cfg(cfg, device=device)
    ema = WarmupEMA(dit, max_decay=0.9999)
    step = load_checkpoint(args.dit_ckpt, dit, ema, device=device)
    ema.copy_to(dit)
    dit.eval()

    requested = [cid for cid in range(len(class_names)) for _ in range(args.samples_per_class)]
    gen_preds: list[int] = []
    gen = torch.Generator(device=device).manual_seed(42)

    with torch.no_grad():
        for start in range(0, len(requested), args.batch_size):
            chunk = requested[start : start + args.batch_size]
            y_batch = torch.tensor(chunk, dtype=torch.long, device=device)
            latents = sample_flow_euler(
                dit,
                (len(chunk), 4, 32, 32),
                num_steps=args.num_steps,
                y=y_batch,
                cfg_scale=args.cfg_scale,
                null_class_idx=len(class_names),
                device=device,
                generator=gen,
            )
            imgs = vae.decode(latents)
            gen_preds.extend(judge(_to_imagenet_norm(imgs)).argmax(dim=-1).cpu().tolist())

    gate4 = evaluate_class_fidelity(gen_preds, requested, class_names, min_overall_acc=0.70)
    rare_fidelity = {class_names[cid]: gate4.per_class_accuracy[class_names[cid]] for cid in rare_ids}
    print(
        f"[GATE 4 - FIDELITY step={step}] passed={gate4.passed} | "
        f"overall_top1={gate4.overall_accuracy:.4f} | rare_mean={sum(rare_fidelity.values())/len(rare_fidelity):.4f}",
        flush=True,
    )

    report = {
        "dit_step": step,
        "gate1_vae": {
            "passed": gate1.passed,
            "acc_raw": acc_raw,
            "acc_recon": acc_recon,
            "overall_drop_pp": gate1.overall_drop_pp,
            "rare_f1_raw": rare_f1_raw,
            "rare_f1_recon": rare_f1_recon,
            "rare_f1_drop_pp": gate1.rare_f1_drop_pp,
        },
        "gate4_class_fidelity": {
            "passed": gate4.passed,
            "overall_accuracy": gate4.overall_accuracy,
            "rare_class_accuracy": rare_fidelity,
            "per_class_accuracy": gate4.per_class_accuracy,
        },
    }
    report_path = args.work_dir / "gates_1_4_report.json"
    report_path.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(f"Saved Gate 1 & 4 report to {report_path}", flush=True)


if __name__ == "__main__":
    main()
