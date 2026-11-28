# Model Card: `plant_disease_synth` (`LatentDiT-S/2`)

## Model Overview
- **Architecture:** Class-conditional Latent Diffusion Transformer (`DiT-S/2`, ~32.5M params: `depth=12`, `hidden_dim=384`, `num_heads=6`, `patch_size=2` -> `256` tokens, `4` input/output latent channels, `38` classes + null CFG class `38`).
- **Training Objective:** Continuous-time Optimal Transport Flow Matching (`x_t = (1-t)x_0 + t x_1`, velocity target `x_1 - x_0`) with warm-up EMA (`min(0.9999, (1+n)/(10+n))`).
- **Provenance:** DiT backbone, flow-matching loss, and Euler/Heun ODE samplers adapted from `flow_matching_ddpm v0.1.0`.
- **Pretrained Dependency:** Frozen `stabilityai/sd-vae-ft-mse` (`scaling_factor = 0.18215`, `fp32` decode upcast).

## Intended Use
- Generating `256×256` RGB synthetic plant leaf images for rare PlantVillage classes (`< 500` training images) to evaluate whether synthetic data improves downstream disease classifiers beyond classic augmentation.
- Demonstrating an OpenAI-shaped `POST /v1/images/generations` FastAPI serving pipeline.

## Out-of-Scope & Limitations
- **Not a clinical or agronomic diagnostic tool.**
- **Lab-background capture bias:** PlantVillage leaves are photographed detached on uniform grey/black backgrounds; synthetic samples inherit this domain and do not replace real field-captured data.
- **Class-conditional only:** Supports the 38 PlantVillage classes via exact class-name lookup, not open-ended text-to-image generation.
