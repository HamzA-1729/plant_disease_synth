"""Latent Diffusion Transformer (DiT) backbone with AdaLN-Zero conditioning.

Adapted from ``flow_matching_ddpm v0.1.0`` (Project 1) for 4-channel VAE latents
``(B, 4, 32, 32)`` with ``patch_size=2`` (256 tokens) and ``num_classes=38``
(null CFG class index 38).
"""

from __future__ import annotations

import math

import torch
import torch.nn as nn


def get_2d_sincos_pos_embed(embed_dim: int, grid_size: int) -> torch.Tensor:
    """Generate fixed 2D sinusoidal positional embeddings ``(grid_size^2, embed_dim)``."""
    if embed_dim % 4 != 0:
        raise ValueError(f"embed_dim ({embed_dim}) must be divisible by 4 for 2D sin-cos.")

    grid_h = torch.arange(grid_size, dtype=torch.float32)
    grid_w = torch.arange(grid_size, dtype=torch.float32)
    mesh_w, mesh_h = torch.meshgrid(grid_w, grid_h, indexing="xy")

    dim_per_axis = embed_dim // 2
    omega = torch.arange(dim_per_axis // 2, dtype=torch.float32)
    omega = 1.0 / (10000.0 ** (omega / (dim_per_axis // 2)))

    out_h = mesh_h.flatten().unsqueeze(1) * omega.unsqueeze(0)
    out_w = mesh_w.flatten().unsqueeze(1) * omega.unsqueeze(0)

    emb_h = torch.cat([torch.sin(out_h), torch.cos(out_h)], dim=1)
    emb_w = torch.cat([torch.sin(out_w), torch.cos(out_w)], dim=1)
    return torch.cat([emb_h, emb_w], dim=1)


class SinusoidalTimeEmbedding(nn.Module):
    """Projects scalar timesteps ``t`` into a harmonic frequency vector."""

    def __init__(self, dim: int) -> None:
        super().__init__()
        if dim % 2 != 0:
            raise ValueError(f"Time embedding dim must be even, got {dim}.")
        half_dim = dim // 2
        frequencies = torch.exp(
            -math.log(10000.0) * torch.arange(half_dim, dtype=torch.float32) / half_dim
        )
        self.register_buffer("frequencies", frequencies)

    def forward(self, t: torch.Tensor) -> torch.Tensor:
        if t.dim() == 0:
            t = t.unsqueeze(0)
        args = t.float().unsqueeze(1) * self.frequencies.unsqueeze(0)
        return torch.cat([torch.sin(args), torch.cos(args)], dim=-1)


class PatchEmbed(nn.Module):
    """Non-overlapping Conv2d patch projection from ``(B, C, H, W)`` to ``(B, N, D)``."""

    def __init__(self, img_size: int, patch_size: int, in_channels: int, hidden_dim: int) -> None:
        super().__init__()
        if img_size % patch_size != 0:
            raise ValueError(f"img_size ({img_size}) must be divisible by patch_size ({patch_size}).")
        self.grid_size = img_size // patch_size
        self.num_patches = self.grid_size * self.grid_size
        self.proj = nn.Conv2d(
            in_channels,
            hidden_dim,
            kernel_size=patch_size,
            stride=patch_size,
            bias=True,
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.proj(x).flatten(2).transpose(1, 2)


class AdaLNZeroBlock(nn.Module):
    """Adaptive LayerNorm-Zero Transformer block (identity at initialization)."""

    def __init__(self, hidden_dim: int, num_heads: int, mlp_ratio: float = 4.0) -> None:
        super().__init__()
        self.norm1 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.attn = nn.MultiheadAttention(hidden_dim, num_heads, batch_first=True)
        self.norm2 = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        mlp_hidden = int(hidden_dim * mlp_ratio)
        self.mlp = nn.Sequential(
            nn.Linear(hidden_dim, mlp_hidden),
            nn.GELU(approximate="tanh"),
            nn.Linear(mlp_hidden, hidden_dim),
        )
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 6 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        g1, b1, a1, g2, b2, a2 = self.adaLN_modulation(c).chunk(6, dim=-1)
        norm_x1 = self.norm1(x) * (1.0 + g1.unsqueeze(1)) + b1.unsqueeze(1)
        attn_out, _ = self.attn(norm_x1, norm_x1, norm_x1, need_weights=False)
        x = x + a1.unsqueeze(1) * attn_out

        norm_x2 = self.norm2(x) * (1.0 + g2.unsqueeze(1)) + b2.unsqueeze(1)
        x = x + a2.unsqueeze(1) * self.mlp(norm_x2)
        return x


class FinalLayer(nn.Module):
    """Zero-initialized final AdaLN projection back to ``patch_size^2 * out_channels``."""

    def __init__(self, hidden_dim: int, patch_size: int, out_channels: int) -> None:
        super().__init__()
        self.norm_final = nn.LayerNorm(hidden_dim, elementwise_affine=False, eps=1e-6)
        self.linear = nn.Linear(hidden_dim, patch_size * patch_size * out_channels, bias=True)
        self.adaLN_modulation = nn.Sequential(
            nn.SiLU(),
            nn.Linear(hidden_dim, 2 * hidden_dim, bias=True),
        )
        nn.init.zeros_(self.adaLN_modulation[1].weight)
        nn.init.zeros_(self.adaLN_modulation[1].bias)
        nn.init.zeros_(self.linear.weight)
        nn.init.zeros_(self.linear.bias)

    def forward(self, x: torch.Tensor, c: torch.Tensor) -> torch.Tensor:
        gamma, beta = self.adaLN_modulation(c).chunk(2, dim=-1)
        x = self.norm_final(x) * (1.0 + gamma.unsqueeze(1)) + beta.unsqueeze(1)
        return self.linear(x)


class LatentDiT(nn.Module):
    """Class-conditional Latent Diffusion Transformer for ``(B, C, H, W)`` VAE latents."""

    def __init__(
        self,
        latent_size: int = 32,
        patch_size: int = 2,
        in_channels: int = 4,
        out_channels: int = 4,
        hidden_dim: int = 384,
        depth: int = 12,
        num_heads: int = 6,
        mlp_ratio: float = 4.0,
        num_classes: int = 38,
        time_scale: float = 1000.0,
    ) -> None:
        super().__init__()
        self.latent_size = latent_size
        self.patch_size = patch_size
        self.in_channels = in_channels
        self.out_channels = out_channels
        self.num_classes = num_classes
        self.time_scale = time_scale

        self.x_embedder = PatchEmbed(latent_size, patch_size, in_channels, hidden_dim)
        grid_size = latent_size // patch_size
        self.num_patches = self.x_embedder.num_patches

        pos_embed = get_2d_sincos_pos_embed(hidden_dim, grid_size)
        self.register_buffer("pos_embed", pos_embed.unsqueeze(0))

        self.time_proj = SinusoidalTimeEmbedding(hidden_dim)
        self.t_embedder = nn.Sequential(
            nn.Linear(hidden_dim, hidden_dim),
            nn.SiLU(),
            nn.Linear(hidden_dim, hidden_dim),
        )
        # Index `num_classes` is reserved for the unconditional CFG null token.
        self.y_embedder = nn.Embedding(num_classes + 1, hidden_dim)

        self.blocks = nn.ModuleList(
            [AdaLNZeroBlock(hidden_dim, num_heads, mlp_ratio) for _ in range(depth)]
        )
        self.final_layer = FinalLayer(hidden_dim, patch_size, out_channels)

    def unpatchify(self, x: torch.Tensor) -> torch.Tensor:
        c = self.out_channels
        p = self.patch_size
        h = w = self.latent_size // p
        x = x.reshape(x.shape[0], h, w, p, p, c)
        x = torch.einsum("nhwpqc->nchpwq", x)
        return x.reshape(x.shape[0], c, h * p, w * p)

    def forward(
        self,
        x: torch.Tensor,
        t: torch.Tensor,
        y: torch.Tensor | None = None,
    ) -> torch.Tensor:
        t_scaled = t.float()
        if t_scaled.max() <= 1.0:
            t_scaled = t_scaled * self.time_scale
        t_emb = self.t_embedder(self.time_proj(t_scaled))

        if y is None:
            y = torch.full((x.shape[0],), self.num_classes, dtype=torch.long, device=x.device)
        c = t_emb + self.y_embedder(y)

        tokens = self.x_embedder(x) + self.pos_embed
        for block in self.blocks:
            tokens = block(tokens, c)
        return self.unpatchify(self.final_layer(tokens, c))
