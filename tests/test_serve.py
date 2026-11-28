"""Unit tests for the OpenAI-shaped /v1/images/generations FastAPI endpoint."""

import base64
import io
from types import SimpleNamespace

import torch
import torch.nn as nn
from fastapi.testclient import TestClient
from PIL import Image

from plant_disease_synth.dit import LatentDiT
from plant_disease_synth.serve import create_app
from plant_disease_synth.vae import FrozenVAE


class _MockVAE256(nn.Module):
    def decode(self, z: torch.Tensor):
        b, _, h, w = z.shape
        return SimpleNamespace(sample=torch.zeros((b, 3, h * 8, w * 8), dtype=torch.float32))


def _make_client(api_key: str | None = None, rate_limit: int = 60) -> TestClient:
    dit = LatentDiT(
        latent_size=32, patch_size=2, in_channels=4, out_channels=4,
        hidden_dim=32, depth=1, num_heads=2, num_classes=2,
    )
    vae = FrozenVAE(_MockVAE256())
    app = create_app(
        dit_model=dit,
        vae=vae,
        class_names=["Apple___Cedar_apple_rust", "Tomato___healthy"],
        device="cpu",
        latent_size=32,
        api_key=api_key,
        rate_limit_per_min=rate_limit,
    )
    return TestClient(app)


def test_generate_valid_256_png_and_validation_errors():
    client = _make_client()

    r_ok = client.post(
        "/v1/images/generations",
        json={"prompt": "apple cedar apple rust", "n": 2, "size": "256x256", "steps": 2, "seed": 7},
    )
    assert r_ok.status_code == 200
    body = r_ok.json()
    assert len(body["data"]) == 2
    img = Image.open(io.BytesIO(base64.b64decode(body["data"][0]["b64_json"])))
    assert img.size == (256, 256)

    # Invalid size -> 400
    r_size = client.post(
        "/v1/images/generations",
        json={"prompt": "tomato healthy", "n": 1, "size": "512x512"},
    )
    assert r_size.status_code == 400

    # Exceeds n cap (4) -> 400
    r_n = client.post(
        "/v1/images/generations",
        json={"prompt": "tomato healthy", "n": 5, "size": "256x256"},
    )
    assert r_n.status_code == 400

    # Unknown prompt -> 400
    r_unk = client.post(
        "/v1/images/generations",
        json={"prompt": "a cat in space", "n": 1, "size": "256x256"},
    )
    assert r_unk.status_code == 400


def test_api_key_and_rate_limit_guardrails():
    client = _make_client(api_key="secret-test-key", rate_limit=2)

    r_unauth = client.post("/v1/images/generations", json={"prompt": "tomato healthy", "steps": 1})
    assert r_unauth.status_code == 401

    headers = {"X-API-Key": "secret-test-key"}
    assert client.post("/v1/images/generations", json={"prompt": "tomato healthy", "steps": 1}, headers=headers).status_code == 200
    assert client.post("/v1/images/generations", json={"prompt": "tomato healthy", "steps": 1}, headers=headers).status_code == 200
    assert client.post("/v1/images/generations", json={"prompt": "tomato healthy", "steps": 1}, headers=headers).status_code == 429
