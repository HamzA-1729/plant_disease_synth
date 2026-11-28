"""Unit tests for FlowMatchingLoss, logit-normal timesteps, batched CFG, and ODE samplers."""

import torch

from plant_disease_synth.dit import LatentDiT
from plant_disease_synth.flow import (
    FlowMatchingLoss,
    eval_model_with_cfg,
    sample_flow_euler,
    sample_flow_heun,
    sample_timesteps,
)


def _tiny_dit() -> LatentDiT:
    torch.manual_seed(0)
    model = LatentDiT(
        latent_size=8,
        patch_size=2,
        in_channels=4,
        out_channels=4,
        hidden_dim=32,
        depth=2,
        num_heads=4,
        num_classes=38,
    )
    # Perturb final_layer so outputs are non-zero for CFG / sampler tests.
    with torch.no_grad():
        model.final_layer.linear.weight.normal_(0.0, 0.02)
    return model


def test_timestep_samplers_bounds():
    for mode in ("uniform", "logit_normal"):
        t = sample_timesteps(256, mode=mode)
        assert t.shape == (256,)
        assert float(t.min()) >= 0.0
        assert float(t.max()) <= 1.0


def test_flow_matching_loss_backward():
    model = _tiny_dit()
    loss_fn = FlowMatchingLoss(model, timestep_sampling="logit_normal")
    x = torch.randn(4, 4, 8, 8)
    y = torch.tensor([0, 5, 12, 38])
    loss, metrics = loss_fn(x, y)
    assert loss.ndim == 0 and torch.isfinite(loss)
    assert metrics["loss"] > 0.0
    loss.backward()
    assert any(p.grad is not None and p.grad.abs().sum().item() > 0 for p in model.parameters())


def test_batched_cfg_matches_manual():
    model = _tiny_dit()
    model.eval()
    x = torch.randn(2, 4, 8, 8)
    t = torch.tensor([0.3, 0.7])
    y = torch.tensor([3, 19])
    null_y = torch.tensor([38, 38])

    with torch.no_grad():
        batched = eval_model_with_cfg(model, x, t, y, cfg_scale=2.5, null_class_idx=38)
        cond = model(x, t, y)
        uncond = model(x, t, null_y)
        manual = uncond + 2.5 * (cond - uncond)

    assert torch.allclose(batched, manual, atol=1e-5)


def test_euler_and_heun_reproducibility():
    model = _tiny_dit()
    y = torch.tensor([1, 2])
    g1 = torch.Generator().manual_seed(123)
    g2 = torch.Generator().manual_seed(123)
    s1 = sample_flow_euler(model, (2, 4, 8, 8), num_steps=4, y=y, cfg_scale=2.0, generator=g1)
    s2 = sample_flow_euler(model, (2, 4, 8, 8), num_steps=4, y=y, cfg_scale=2.0, generator=g2)
    assert torch.equal(s1, s2)

    g3 = torch.Generator().manual_seed(123)
    h1 = sample_flow_heun(model, (2, 4, 8, 8), num_steps=2, y=y, cfg_scale=2.0, generator=g3)
    assert h1.shape == (2, 4, 8, 8) and torch.isfinite(h1).all()
