"""Unit tests for LatentDiT shapes, AdaLN-Zero identity init, and config parameter counts."""

from pathlib import Path

import torch
import yaml

from plant_disease_synth.dit import AdaLNZeroBlock, LatentDiT


def test_latent_dit_shapes_and_zero_init():
    model = LatentDiT(
        latent_size=32,
        patch_size=2,
        in_channels=4,
        out_channels=4,
        hidden_dim=64,
        depth=2,
        num_heads=4,
        num_classes=38,
    )
    assert model.num_patches == 256

    x = torch.randn(2, 4, 32, 32)
    t = torch.tensor([0.25, 0.75])
    y = torch.tensor([0, 37])

    out = model(x, t, y)
    assert out.shape == (2, 4, 32, 32)
    # FinalLayer is zero-initialized -> exact zero output at step 0.
    assert torch.allclose(out, torch.zeros_like(out))


def test_adaln_zero_block_is_exact_identity_at_init():
    block = AdaLNZeroBlock(hidden_dim=64, num_heads=4)
    x = torch.randn(2, 16, 64)
    c = torch.randn(2, 64)
    assert torch.allclose(block(x, c), x)


def test_config_parameter_counts_match_dit_xs_and_dit_s():
    for cfg_name, expected_min, expected_max in [
        ("configs/dit_xs.yaml", 9_000_000, 11_000_000),
        ("configs/dit_s.yaml", 31_000_000, 34_000_000),
    ]:
        cfg = yaml.safe_load(Path(cfg_name).read_text(encoding="utf-8"))
        m = cfg["model"]
        model = LatentDiT(
            latent_size=cfg["data"]["latent_size"],
            patch_size=m["patch_size"],
            in_channels=m["in_channels"],
            out_channels=m["out_channels"],
            hidden_dim=m["hidden_dim"],
            depth=m["depth"],
            num_heads=m["num_heads"],
            mlp_ratio=m["mlp_ratio"],
            num_classes=m["num_classes"],
            time_scale=m["time_scale"],
        )
        n_params = sum(p.numel() for p in model.parameters())
        assert expected_min <= n_params <= expected_max, (
            f"{cfg_name}: expected {expected_min:,}..{expected_max:,}, got {n_params:,}"
        )
