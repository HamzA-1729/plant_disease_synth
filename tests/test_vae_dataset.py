"""Unit tests for FrozenVAE scaling/fp32-decode and deduplicated stratified dataset splits."""

from pathlib import Path
from types import SimpleNamespace

import torch
import torch.nn as nn
from PIL import Image

from plant_disease_synth.dataset import (
    LatentCacheDataset,
    build_stratified_splits,
    normalize_class_name,
)
from plant_disease_synth.vae import LATENT_SCALE, FrozenVAE, precompute_latent_cache


class _MockVAE(nn.Module):
    """Minimal mock mimicking diffusers AutoencoderKL encode/decode contract."""

    def __init__(self) -> None:
        super().__init__()
        self.dummy = nn.Parameter(torch.ones(1))
        self.last_decode_dtype: torch.dtype | None = None

    def encode(self, x: torch.Tensor):
        b, _, h, w = x.shape
        latents = torch.full((b, 4, h // 8, w // 8), 2.0, dtype=x.dtype, device=x.device)
        return SimpleNamespace(
            latent_dist=SimpleNamespace(mode=lambda: latents, sample=lambda: latents)
        )

    def decode(self, z: torch.Tensor):
        self.last_decode_dtype = z.dtype
        b, _, h, w = z.shape
        out = torch.full((b, 3, h * 8, w * 8), float(z.mean().item()), dtype=z.dtype, device=z.device)
        return SimpleNamespace(sample=out)


def test_frozen_vae_scaling_and_fp32_decode_upcast():
    mock = _MockVAE()
    vae = FrozenVAE(mock, latent_scale=LATENT_SCALE)
    assert all(not p.requires_grad for p in vae.parameters())

    imgs = torch.zeros(2, 3, 32, 32, dtype=torch.float16)
    z = vae.encode(imgs)
    assert z.shape == (2, 4, 4, 4)
    assert torch.allclose(z, torch.full_like(z, 2.0 * LATENT_SCALE))

    # Pass fp16 latents to decode -> must upcast to float32 before calling underlying VAE.
    decoded = vae.decode(z.to(torch.float16))
    assert mock.last_decode_dtype == torch.float32
    assert decoded.dtype == torch.float32
    assert decoded.shape == (2, 3, 32, 32)
    assert float(decoded.min()) >= -1.0 and float(decoded.max()) <= 1.0


def test_build_stratified_splits_deduplication_and_rare_classes(tmp_path: Path):
    # Create 2 synthetic classes: class A has 12 unique + 2 exact duplicates; class B has 25 unique.
    cls_a = tmp_path / "Apple___Cedar_apple_rust"
    cls_b = tmp_path / "Tomato___healthy"
    cls_a.mkdir()
    cls_b.mkdir()

    for i in range(12):
        Image.new("RGB", (16, 16), color=(i * 10, 0, 0)).save(cls_a / f"a_{i}.png")
    # Exact duplicate of a_0.png
    Image.new("RGB", (16, 16), color=(0, 0, 0)).save(cls_a / "a_dup.png")
    for i in range(25):
        Image.new("RGB", (16, 16), color=(0, (i + 1) * 10, 0)).save(cls_b / f"b_{i}.png")

    manifest = build_stratified_splits(
        tmp_path, val_ratio=0.2, test_ratio=0.2, rare_class_threshold=15, seed=42
    )
    assert manifest["duplicates_removed"] == 1
    assert manifest["rare_classes"] == ["Apple___Cedar_apple_rust"]
    assert normalize_class_name("Apple___Cedar_apple_rust") == "apple cedar apple rust"

    # Zero overlap across train / val / test hashes
    h_train = {r["sha256"] for r in manifest["splits"]["train"]}
    h_val = {r["sha256"] for r in manifest["splits"]["val"]}
    h_test = {r["sha256"] for r in manifest["splits"]["test"]}
    assert not (h_train & h_val) and not (h_train & h_test) and not (h_val & h_test)


def test_precompute_and_load_latent_cache(tmp_path: Path):
    vae = FrozenVAE(_MockVAE())
    loader = [(torch.zeros(4, 3, 32, 32), torch.tensor([0, 1, 0, 1]))]
    cache_path = tmp_path / "latents.pt"
    precompute_latent_cache(vae, loader, cache_path, ["a", "b"], device=torch.device("cpu"))

    ds = LatentCacheDataset(cache_path, random_flip=True)
    assert len(ds) == 4
    z, label = ds[0]
    assert z.shape == (4, 4, 4) and z.dtype == torch.float32
    assert label.item() == 0
