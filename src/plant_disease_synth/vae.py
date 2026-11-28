"""Frozen sd-vae-ft-mse wrapper with 0.18215 scaling and fp32 decode upcast."""

from __future__ import annotations

from pathlib import Path
from typing import Any

import torch
import torch.nn as nn

LATENT_SCALE: float = 0.18215
DEFAULT_VAE_ID: str = "stabilityai/sd-vae-ft-mse"


class FrozenVAE(nn.Module):
    """Thin frozen wrapper around ``stabilityai/sd-vae-ft-mse``.

    Enforces two critical invariants:
    1. Multiplies encoded latents by ``0.18215`` and divides by ``0.18215`` before decoding.
    2. Always upcasts latents and runs the decoder in ``torch.float32`` (matching
       ``force_upcast: true`` in the sd-vae-ft-mse config).
    """

    def __init__(self, vae: nn.Module, latent_scale: float = LATENT_SCALE) -> None:
        super().__init__()
        self.vae = vae
        self.latent_scale = float(latent_scale)
        self.vae.eval()
        for param in self.vae.parameters():
            param.requires_grad_(False)

    @classmethod
    def from_pretrained(
        cls,
        model_id: str = DEFAULT_VAE_ID,
        device: torch.device | str = "cpu",
    ) -> FrozenVAE:
        from diffusers import AutoencoderKL

        vae = AutoencoderKL.from_pretrained(model_id).to(device=device, dtype=torch.float32)
        return cls(vae=vae)

    @torch.no_grad()
    def encode(self, images: torch.Tensor, sample: bool = False) -> torch.Tensor:
        """Encode ``[-1, 1]`` RGB images ``(B, 3, H, W)`` to scaled latents ``(B, 4, H/8, W/8)``."""
        posterior = self.vae.encode(images.to(dtype=torch.float32)).latent_dist
        latents = posterior.sample() if sample else posterior.mode()
        return latents * self.latent_scale

    @torch.no_grad()
    def decode(self, latents: torch.Tensor) -> torch.Tensor:
        """Decode scaled latents in ``torch.float32`` to ``[-1, 1]`` RGB images."""
        unscaled = latents.to(dtype=torch.float32) / self.latent_scale
        decoded = self.vae.decode(unscaled).sample
        return torch.clamp(decoded, -1.0, 1.0)


@torch.no_grad()
def precompute_latent_cache(
    vae: FrozenVAE,
    dataloader: Any,
    output_path: Path,
    class_names: list[str],
    device: torch.device,
) -> Path:
    """Pre-encode original and horizontally flipped images into an ``fp16`` latent cache."""
    orig_chunks: list[torch.Tensor] = []
    flip_chunks: list[torch.Tensor] = []
    label_chunks: list[torch.Tensor] = []

    for images, labels in dataloader:
        images = images.to(device)
        z_orig = vae.encode(images, sample=False).to(dtype=torch.float16).cpu()
        z_flip = vae.encode(torch.flip(images, dims=[-1]), sample=False).to(dtype=torch.float16).cpu()
        orig_chunks.append(z_orig)
        flip_chunks.append(z_flip)
        label_chunks.append(labels.to(dtype=torch.long).cpu())

    output_path.parent.mkdir(parents=True, exist_ok=True)
    torch.save(
        {
            "orig_latents": torch.cat(orig_chunks, dim=0),
            "flip_latents": torch.cat(flip_chunks, dim=0),
            "labels": torch.cat(label_chunks, dim=0),
            "class_names": list(class_names),
            "latent_scale": vae.latent_scale,
        },
        output_path,
    )
    return output_path
