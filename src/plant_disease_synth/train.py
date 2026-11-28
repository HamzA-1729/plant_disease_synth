"""GPU-portable Latent DiT Flow Matching trainer with warm-up EMA and Drive resumption."""

from __future__ import annotations

import argparse
import copy
import time
from pathlib import Path
from typing import Any

import torch
import torch.nn as nn
import yaml
from torch.utils.data import DataLoader

from plant_disease_synth.dataset import LatentCacheDataset
from plant_disease_synth.dit import LatentDiT
from plant_disease_synth.flow import FlowMatchingLoss


class WarmupEMA:
    """Exponential Moving Average with step warm-up ``min(max_decay, (1 + n) / (10 + n))``.

    Prevents short runs (e.g., 5k-step smoke tests) from remaining heavily biased
    toward random initialization weights.
    """

    def __init__(self, model: nn.Module, max_decay: float = 0.9999) -> None:
        self.max_decay = float(max_decay)
        self.num_updates = 0
        self.shadow = {k: v.detach().clone() for k, v in model.state_dict().items()}

    def current_decay(self) -> float:
        n = self.num_updates
        return min(self.max_decay, (1.0 + n) / (10.0 + n))

    @torch.no_grad()
    def update(self, model: nn.Module) -> float:
        decay = self.current_decay()
        for k, v in model.state_dict().items():
            if v.dtype.is_floating_point:
                self.shadow[k].mul_(decay).add_(v.detach(), alpha=1.0 - decay)
            else:
                self.shadow[k].copy_(v.detach())
        self.num_updates += 1
        return decay

    def copy_to(self, model: nn.Module) -> None:
        model.load_state_dict(self.shadow, strict=True)

    def state_dict(self) -> dict[str, Any]:
        return {
            "max_decay": self.max_decay,
            "num_updates": self.num_updates,
            "shadow": self.shadow,
        }

    def load_state_dict(self, state: dict[str, Any]) -> None:
        self.max_decay = float(state["max_decay"])
        self.num_updates = int(state["num_updates"])
        self.shadow = {k: v.clone() for k, v in state["shadow"].items()}


def select_amp_dtype(device: torch.device) -> tuple[torch.dtype, bool]:
    """Return ``(amp_dtype, use_grad_scaler)`` based on hardware capabilities."""
    if device.type != "cuda":
        return torch.float32, False
    if torch.cuda.is_bf16_supported():
        return torch.bfloat16, False
    return torch.float16, True


def build_dit_from_cfg(cfg: dict[str, Any], device: torch.device) -> LatentDiT:
    m = cfg["model"]
    return LatentDiT(
        latent_size=int(cfg["data"]["latent_size"]),
        patch_size=int(m["patch_size"]),
        in_channels=int(m["in_channels"]),
        out_channels=int(m["out_channels"]),
        hidden_dim=int(m["hidden_dim"]),
        depth=int(m["depth"]),
        num_heads=int(m["num_heads"]),
        mlp_ratio=float(m.get("mlp_ratio", 4.0)),
        num_classes=int(m["num_classes"]),
        time_scale=float(m.get("time_scale", 1000.0)),
    ).to(device)


def save_checkpoint(
    path: Path,
    step: int,
    model: nn.Module,
    ema: WarmupEMA,
    optimizer: torch.optim.Optimizer,
    scaler: torch.amp.GradScaler | None,
    cfg: dict[str, Any],
) -> Path:
    path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "step": step,
            "model_state_dict": model.state_dict(),
            "ema_state_dict": ema.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scaler_state_dict": scaler.state_dict() if scaler is not None else None,
            "cfg": copy.deepcopy(cfg),
        },
        path,
    )
    return path


def load_checkpoint(
    path: Path,
    model: nn.Module,
    ema: WarmupEMA,
    optimizer: torch.optim.Optimizer | None = None,
    scaler: torch.amp.GradScaler | None = None,
    device: torch.device = torch.device("cpu"),
) -> int:
    ckpt = torch.load(path, map_location=device, weights_only=True)
    model.load_state_dict(ckpt["model_state_dict"])
    ema.load_state_dict(ckpt["ema_state_dict"])
    if optimizer is not None and ckpt.get("optimizer_state_dict") is not None:
        optimizer.load_state_dict(ckpt["optimizer_state_dict"])
    if scaler is not None and ckpt.get("scaler_state_dict") is not None:
        scaler.load_state_dict(ckpt["scaler_state_dict"])
    return int(ckpt["step"])


def train_latent_dit(
    cfg: dict[str, Any],
    cache_path: Path,
    checkpoint_dir: Path,
    resume_path: Path | None = None,
    max_steps_override: int | None = None,
    timestep_sampling_override: str | None = None,
    benchmark_steps: int | None = None,
) -> Path:
    """Train LatentDiT on pre-encoded fp16 VAE latents with resumable checkpointing."""
    seed = int(cfg.get("seed", 42))
    torch.manual_seed(seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    amp_dtype, use_scaler = select_amp_dtype(device)

    train_cfg = cfg["training"]
    max_steps = benchmark_steps or max_steps_override or int(train_cfg["max_steps"])
    ts_mode = timestep_sampling_override or str(train_cfg.get("timestep_sampling", "logit_normal"))
    null_class_idx = int(cfg["model"]["num_classes"])
    label_dropout = float(train_cfg.get("label_dropout", 0.10))
    grad_clip = float(train_cfg.get("grad_clip", 1.0))

    dataset = LatentCacheDataset(cache_path, random_flip=True)
    loader = DataLoader(
        dataset,
        batch_size=int(train_cfg["batch_size"]),
        shuffle=True,
        drop_last=len(dataset) >= int(train_cfg["batch_size"]),
        pin_memory=(device.type == "cuda"),
    )

    model = build_dit_from_cfg(cfg, device=device)
    loss_fn = FlowMatchingLoss(model, timestep_sampling=ts_mode)
    ema = WarmupEMA(model, max_decay=float(train_cfg.get("ema_decay", 0.9999)))
    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=float(train_cfg["lr"]),
        weight_decay=float(train_cfg.get("weight_decay", 0.0)),
    )
    scaler = torch.amp.GradScaler("cuda", enabled=use_scaler) if device.type == "cuda" else None

    start_step = 0
    if resume_path is not None and resume_path.exists():
        start_step = load_checkpoint(resume_path, model, ema, optimizer, scaler, device=device)
        print(f"Resumed from {resume_path} at step {start_step}")

    log_interval = int(train_cfg.get("log_interval", 100))
    ckpt_interval = int(train_cfg.get("ckpt_interval", 1000))

    model.train()
    data_iter = iter(loader)
    step = start_step
    t0 = time.perf_counter()

    while step < max_steps:
        try:
            latents, labels = next(data_iter)
        except StopIteration:
            data_iter = iter(loader)
            latents, labels = next(data_iter)

        latents = latents.to(device, non_blocking=True)
        labels = labels.to(device, non_blocking=True)

        if label_dropout > 0.0:
            drop_mask = torch.rand(labels.shape, device=device) < label_dropout
            labels = torch.where(drop_mask, torch.full_like(labels, null_class_idx), labels)

        optimizer.zero_grad(set_to_none=True)
        with torch.amp.autocast(
            device_type=device.type, dtype=amp_dtype, enabled=(device.type == "cuda")
        ):
            loss, _ = loss_fn(latents, labels)

        if scaler is not None and use_scaler:
            scaler.scale(loss).backward()
            scaler.unscale_(optimizer)
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            scaler.step(optimizer)
            scaler.update()
        else:
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), grad_clip)
            optimizer.step()

        decay_now = ema.update(model)
        step += 1

        if step % log_interval == 0 or step == max_steps:
            elapsed = time.perf_counter() - t0
            steps_per_sec = (step - start_step) / max(elapsed, 1e-6)
            print(
                f"[DiT] step {step:6d}/{max_steps} | loss={loss.item():.4f} | "
                f"ema_decay={decay_now:.5f} | {steps_per_sec:.2f} steps/s | dtype={amp_dtype}"
            )

        if benchmark_steps is None and (step % ckpt_interval == 0 or step == max_steps):
            save_checkpoint(
                checkpoint_dir / "latest.pt", step, model, ema, optimizer, scaler, cfg
            )

    final_path = checkpoint_dir / f"dit_step{step}.pt"
    if benchmark_steps is None:
        save_checkpoint(final_path, step, model, ema, optimizer, scaler, cfg)
    return final_path


def main() -> None:
    parser = argparse.ArgumentParser(description="Train LatentDiT with Flow Matching.")
    parser.add_argument("--config", type=Path, default=Path("configs/dit_s.yaml"))
    parser.add_argument("--cache-path", type=Path, required=True)
    parser.add_argument("--checkpoint-dir", type=Path, default=Path("checkpoints/dit"))
    parser.add_argument("--resume", type=Path, default=None)
    parser.add_argument("--max-steps", type=int, default=None)
    parser.add_argument("--timestep-sampling", type=str, default=None)
    parser.add_argument("--benchmark-steps", type=int, default=None)
    args = parser.parse_args()

    cfg = yaml.safe_load(args.config.read_text(encoding="utf-8"))
    train_latent_dit(
        cfg=cfg,
        cache_path=args.cache_path,
        checkpoint_dir=args.checkpoint_dir,
        resume_path=args.resume,
        max_steps_override=args.max_steps,
        timestep_sampling_override=args.timestep_sampling,
        benchmark_steps=args.benchmark_steps,
    )


if __name__ == "__main__":
    main()
