"""OpenAI-shaped FastAPI serving endpoint for LatentDiT plant disease synthesis."""

from __future__ import annotations

import asyncio
import base64
import io
import os
import time
from collections import defaultdict, deque
from typing import Any

import numpy as np
import torch
from fastapi import FastAPI, Header, HTTPException, Request
from PIL import Image
from pydantic import BaseModel, Field

from plant_disease_synth.dataset import normalize_class_name
from plant_disease_synth.flow import sample_flow_euler, sample_flow_heun

SUPPORTED_SIZE = "256x256"
MAX_IMAGES_PER_REQUEST = 4


class ImageGenerationRequest(BaseModel):
    """OpenAI-shaped Images API request with explicit flow-matching extensions."""

    model: str = Field(default="plant-disease-dit-s2")
    prompt: str = Field(..., description="PlantVillage class name (e.g. 'apple cedar apple rust')")
    n: int = Field(default=1, ge=1)
    size: str = Field(default=SUPPORTED_SIZE)
    response_format: str = Field(default="b64_json")
    # Explicit non-OpenAI extensions for ODE sampling control
    steps: int = Field(default=20, ge=1, le=100)
    cfg_scale: float = Field(default=2.0, ge=1.0, le=10.0)
    seed: int | None = Field(default=None)
    solver: str = Field(default="euler")


class ImageData(BaseModel):
    b64_json: str


class ImageGenerationResponse(BaseModel):
    created: int
    data: list[ImageData]


def _tensor_to_png_b64(img_tensor: torch.Tensor) -> str:
    """Convert a ``[-1, 1]`` ``(3, H, W)`` float tensor to a base64-encoded PNG string."""
    arr = ((img_tensor.clamp(-1.0, 1.0) + 1.0) * 127.5).round().to(torch.uint8)
    pil_img = Image.fromarray(arr.permute(1, 2, 0).cpu().numpy().astype(np.uint8), mode="RGB")
    buf = io.BytesIO()
    pil_img.save(buf, format="PNG")
    return base64.b64encode(buf.getvalue()).decode("ascii")


def create_app(
    dit_model: torch.nn.Module | None = None,
    vae: Any = None,
    class_names: list[str] | None = None,
    device: torch.device | str = "cpu",
    latent_size: int = 32,
    api_key: str | None = None,
    rate_limit_per_min: int = 60,
) -> FastAPI:
    """Build the FastAPI app with serialized GPU access, API key, and rate limiting."""
    dev = torch.device(device)
    names = list(class_names or [])
    prompt_to_id = {normalize_class_name(name): idx for idx, name in enumerate(names)}
    null_class_idx = len(names)
    gpu_lock = asyncio.Lock()
    req_timestamps: dict[str, deque[float]] = defaultdict(deque)
    required_key = api_key if api_key is not None else os.environ.get("PLANT_SYNTH_API_KEY")

    app = FastAPI(
        title="Plant Disease Synthesis API",
        description="OpenAI-shaped /v1/images/generations endpoint backed by LatentDiT + sd-vae-ft-mse.",
        version="0.1.0",
    )

    @app.get("/health")
    async def health() -> dict[str, Any]:
        return {
            "status": "ok",
            "model_loaded": dit_model is not None and vae is not None,
            "num_classes": len(names),
            "supported_size": SUPPORTED_SIZE,
        }

    @app.get("/v1/classes")
    async def list_classes() -> dict[str, list[str]]:
        return {"classes": sorted(prompt_to_id.keys())}

    @app.post("/v1/images/generations", response_model=ImageGenerationResponse)
    async def generate_images(
        req: ImageGenerationRequest,
        request: Request,
        x_api_key: str | None = Header(default=None),
    ) -> ImageGenerationResponse:
        if required_key and x_api_key != required_key:
            raise HTTPException(status_code=401, detail="Invalid or missing X-API-Key header.")

        client_ip = request.client.host if request.client else "unknown"
        now = time.monotonic()
        window = req_timestamps[client_ip]
        while window and (now - window[0]) > 60.0:
            window.popleft()
        if len(window) >= rate_limit_per_min:
            raise HTTPException(status_code=429, detail="Rate limit exceeded. Try again later.")
        window.append(now)

        if req.size != SUPPORTED_SIZE:
            raise HTTPException(
                status_code=400,
                detail=f"Unsupported size '{req.size}'. Only '{SUPPORTED_SIZE}' is supported.",
            )
        if req.n > MAX_IMAGES_PER_REQUEST:
            raise HTTPException(
                status_code=400,
                detail=f"Requested n={req.n} exceeds max {MAX_IMAGES_PER_REQUEST} images per request.",
            )
        if req.response_format != "b64_json":
            raise HTTPException(status_code=400, detail="Only response_format='b64_json' is supported.")
        if req.solver not in {"euler", "heun"}:
            raise HTTPException(status_code=400, detail="solver must be 'euler' or 'heun'.")
        if dit_model is None or vae is None:
            raise HTTPException(status_code=503, detail="Model or VAE is not loaded.")

        norm_prompt = normalize_class_name(req.prompt)
        if norm_prompt not in prompt_to_id:
            sample_classes = sorted(prompt_to_id.keys())[:5]
            raise HTTPException(
                status_code=400,
                detail=(
                    f"Unknown plant disease class '{req.prompt}'. "
                    f"Call GET /v1/classes for all {len(prompt_to_id)} valid classes "
                    f"(examples: {sample_classes})."
                ),
            )

        class_id = prompt_to_id[norm_prompt]
        y = torch.full((req.n,), class_id, dtype=torch.long, device=dev)
        gen = torch.Generator(device=dev)
        if req.seed is not None:
            gen.manual_seed(req.seed)

        async with gpu_lock:
            sampler = sample_flow_euler if req.solver == "euler" else sample_flow_heun
            latents = sampler(
                model=dit_model,
                shape=(req.n, 4, latent_size, latent_size),
                num_steps=req.steps,
                y=y,
                cfg_scale=req.cfg_scale,
                null_class_idx=null_class_idx,
                device=dev,
                generator=gen,
            )
            images = vae.decode(latents)

        data = [ImageData(b64_json=_tensor_to_png_b64(images[i])) for i in range(req.n)]
        return ImageGenerationResponse(created=int(time.time()), data=data)

    return app


app = create_app()
