"""Unit tests for WarmupEMA, resumable checkpoints, and pre-registered evaluation gates."""

from pathlib import Path

import torch

from plant_disease_synth.classifier_utility import (
    compute_class_weights,
    evaluate_class_fidelity,
    evaluate_vae_preservation_gate,
    summarize_multi_seed_metrics,
)
from plant_disease_synth.dit import LatentDiT
from plant_disease_synth.train import WarmupEMA, load_checkpoint, save_checkpoint


def test_warmup_ema_converges_fast_unlike_constant_09999():
    model = torch.nn.Linear(4, 4, bias=False)
    torch.nn.init.zeros_(model.weight)
    ema = WarmupEMA(model, max_decay=0.9999)

    assert abs(ema.current_decay() - 0.1) < 1e-6

    # Shift model weights to 1.0 and run 50 updates: warm-up EMA should move close to 1.0
    # (whereas constant 0.9999 would still be at ~0.005!).
    with torch.no_grad():
        model.weight.fill_(1.0)
    for _ in range(50):
        ema.update(model)

    mean_shadow = float(ema.shadow["weight"].mean().item())
    assert mean_shadow > 0.80, f"WarmupEMA moved too slowly: {mean_shadow:.4f}"


def test_resumable_checkpoint_round_trip(tmp_path: Path):
    model = LatentDiT(
        latent_size=8, patch_size=2, in_channels=4, out_channels=4,
        hidden_dim=32, depth=1, num_heads=2, num_classes=4,
    )
    ema = WarmupEMA(model, max_decay=0.999)
    opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
    ema.update(model)

    ckpt_path = tmp_path / "latest.pt"
    save_checkpoint(ckpt_path, step=42, model=model, ema=ema, optimizer=opt, scaler=None, cfg={})

    model2 = LatentDiT(
        latent_size=8, patch_size=2, in_channels=4, out_channels=4,
        hidden_dim=32, depth=1, num_heads=2, num_classes=4,
    )
    ema2 = WarmupEMA(model2, max_decay=0.999)
    opt2 = torch.optim.AdamW(model2.parameters(), lr=1e-4)
    loaded_step = load_checkpoint(ckpt_path, model2, ema2, opt2, scaler=None)

    assert loaded_step == 42
    assert ema2.num_updates == 1
    for p1, p2 in zip(model.parameters(), model2.parameters()):
        assert torch.equal(p1, p2)


def test_pre_registered_gates_and_multi_seed_summary():
    pass_gate = evaluate_vae_preservation_gate(0.98, 0.965, 0.92, 0.89)
    assert pass_gate.passed

    fail_gate = evaluate_vae_preservation_gate(0.98, 0.94, 0.92, 0.85)
    assert not fail_gate.passed

    fid = evaluate_class_fidelity(
        preds=[0, 0, 1, 1, 1],
        requested_classes=[0, 1, 1, 1, 1],
        class_names=["rare_a", "common_b"],
        min_overall_acc=0.70,
    )
    assert fid.passed and fid.overall_accuracy == 0.80
    assert fid.per_class_accuracy["rare_a"] == 1.0
    assert fid.per_class_accuracy["common_b"] == 0.75

    summary = summarize_multi_seed_metrics([0.80, 0.82, 0.84])
    assert summary.n_seeds == 3 and abs(summary.mean - 0.82) < 1e-6 and summary.ci95_half_width > 0

    w = compute_class_weights([0, 0, 1, 1, 1, 1, 1, 1], num_classes=2)
    assert w[0] > w[1]
