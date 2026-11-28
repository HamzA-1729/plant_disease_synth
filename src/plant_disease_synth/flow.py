"""Optimal Transport Flow Matching loss, SD3 logit-normal timesteps, and ODE samplers.

Adapted from ``flow_matching_ddpm v0.1.0`` for unbounded 4-channel VAE latents
``(B, 4, 32, 32)`` with ``null_class_idx=38`` for PlantVillage CFG.
"""

from __future__ import annotations

import torch
import torch.nn as nn
import torch.nn.functional as F


def sample_timesteps(
    batch_size: int,
    mode: str = "logit_normal",
    device: torch.device | None = None,
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """Sample continuous training timesteps ``t in (0, 1)``.

    - ``"uniform"``: ``t ~ U[0, 1]``.
    - ``"logit_normal"`` (SD3, Esser et al. 2024): ``t = sigmoid(N(0, 1))``.
    """
    if mode == "uniform":
        return torch.rand(batch_size, device=device, generator=generator, dtype=torch.float32)
    if mode == "logit_normal":
        z = torch.randn(batch_size, device=device, generator=generator, dtype=torch.float32)
        return torch.sigmoid(z).clamp(min=1e-5, max=1.0 - 1e-5)
    raise ValueError(f"Unknown timestep_sampling mode: {mode!r}. Expected 'uniform' or 'logit_normal'.")


class FlowMatchingLoss(nn.Module):
    """Continuous-time Optimal Transport Flow Matching velocity regression loss."""

    def __init__(self, model: nn.Module, timestep_sampling: str = "logit_normal") -> None:
        super().__init__()
        self.model = model
        self.timestep_sampling = timestep_sampling

    def forward(
        self,
        x_data: torch.Tensor,
        y: torch.Tensor | None = None,
        generator: torch.Generator | None = None,
    ) -> tuple[torch.Tensor, dict[str, float]]:
        bsz = x_data.shape[0]
        device = x_data.device

        t = sample_timesteps(bsz, mode=self.timestep_sampling, device=device, generator=generator)
        x_noise = torch.randn(x_data.shape, device=device, dtype=x_data.dtype, generator=generator)

        t_view = t.to(dtype=x_data.dtype).view(bsz, *([1] * (x_data.dim() - 1)))
        x_t = (1.0 - t_view) * x_noise + t_view * x_data
        target_velocity = x_data - x_noise

        pred_velocity = self.model(x_t, t, y)
        loss = F.mse_loss(pred_velocity, target_velocity)
        return loss, {"loss": float(loss.item())}


def eval_model_with_cfg(
    model: nn.Module,
    x: torch.Tensor,
    t: torch.Tensor,
    y: torch.Tensor | None = None,
    cfg_scale: float = 1.0,
    null_class_idx: int = 38,
) -> torch.Tensor:
    """Evaluate conditional and unconditional predictions in a single batched pass."""
    if cfg_scale <= 1.0 or y is None:
        return model(x, t, y)

    bsz = x.shape[0]
    x_in = torch.cat([x, x], dim=0)
    t_in = torch.cat([t, t], dim=0)
    null_y = torch.full((bsz,), null_class_idx, dtype=torch.long, device=x.device)
    y_in = torch.cat([y, null_y], dim=0)

    pred_cond, pred_uncond = model(x_in, t_in, y_in).chunk(2, dim=0)
    return pred_uncond + cfg_scale * (pred_cond - pred_uncond)


@torch.no_grad()
def sample_flow_euler(
    model: nn.Module,
    shape: tuple[int, ...],
    num_steps: int = 20,
    y: torch.Tensor | None = None,
    cfg_scale: float = 2.0,
    null_class_idx: int = 38,
    device: torch.device = torch.device("cpu"),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """1st-order Euler ODE solver in latent space (no [-1, 1] clamping on latents)."""
    model.eval()
    x = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
    dt = 1.0 / num_steps

    for step in range(num_steps):
        t = torch.full((shape[0],), step * dt, device=device, dtype=torch.float32)
        v = eval_model_with_cfg(
            model, x, t, y=y, cfg_scale=cfg_scale, null_class_idx=null_class_idx
        )
        x = x + dt * v
    return x


@torch.no_grad()
def sample_flow_heun(
    model: nn.Module,
    shape: tuple[int, ...],
    num_steps: int = 10,
    y: torch.Tensor | None = None,
    cfg_scale: float = 2.0,
    null_class_idx: int = 38,
    device: torch.device = torch.device("cpu"),
    generator: torch.Generator | None = None,
) -> torch.Tensor:
    """2nd-order Heun predictor-corrector ODE solver in latent space."""
    model.eval()
    x = torch.randn(shape, device=device, generator=generator, dtype=torch.float32)
    dt = 1.0 / num_steps

    for step in range(num_steps):
        t_curr = torch.full((shape[0],), step * dt, device=device, dtype=torch.float32)
        t_next = torch.full(
            (shape[0],), min(1.0, (step + 1) * dt), device=device, dtype=torch.float32
        )
        v_curr = eval_model_with_cfg(
            model, x, t_curr, y=y, cfg_scale=cfg_scale, null_class_idx=null_class_idx
        )
        x_pred = x + dt * v_curr
        v_next = eval_model_with_cfg(
            model, x_pred, t_next, y=y, cfg_scale=cfg_scale, null_class_idx=null_class_idx
        )
        x = x + 0.5 * dt * (v_curr + v_next)
    return x
