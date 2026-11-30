# System Architecture & Technical Blueprint (`plant_disease_synth`)

> **Who this document is for:** Anyone who clones this repository and wants a complete, end-to-end understanding of **every model**, **parameter count**, **tensor shape**, **training recipe**, and **design decision** in the system. For quickstart and headline results, see [README.md](README.md).

---

## 1. Model Inventory: What Is From Scratch vs. Frozen vs. Fine-Tuned

| Model | Role | Origin | Params | Trainable? | Precision |
| :--- | :--- | :--- | :---: | :---: | :---: |
| **`LatentDiT-S/2`** (`dit.py`) | **Main Generator** (38-class conditional) | **Built & trained from scratch** (adapted from `flow_matching_ddpm v0.1.0`) | **~32.5M** | Yes (`25,000` steps) | `bf16` (L4/A100) / `fp16+GradScaler` (T4) |
| **`LatentDiT-XS/2`** (`dit.py`) | Smoke-test & ablation generator | **Built & trained from scratch** | **~9.8M** | Yes (`5,000` steps) | `bf16` / `fp16` |
| **`sd-vae-ft-mse`** (`vae.py`) | Pixel ↔ Latent compressor (`256×256×3` ↔ `32×32×4`) | Pretrained (`stabilityai/sd-vae-ft-mse`) | ~83.6M | **Frozen** (`requires_grad=False`) | Encode `fp32` → cache `fp16`; **Decode strictly `fp32`** |
| **`ResNet-18`** (`classifier_utility.py`) | Evaluation judge (Gates 1 & 4) + downstream utility baselines (Gate 5) | ImageNet-pretrained (`torchvision`), 38-class head | ~11.2M | Full fine-tuning (`AdamW`, `lr=3e-4`) | `fp32` |

---

## 2. End-to-End Tensor & Data Flow

```text
1. Raw PlantVillage RGB (256, 256, 3) in [-1, 1]
        │  [dataset.py] SHA-256 deduplication (21 dups removed) -> stratified 80/10/10 split
        ▼
2. Frozen sd-vae-ft-mse Encoder (prepare_cache.py)
        │  Encodes orig + horizontal flip -> multiplies by LATENT_SCALE = 0.18215
        ▼
3. Persistent fp16 Latent Cache (~890 MB on Google Drive)
        │  orig_latents, flip_latents: (N_train, 4, 32, 32) fp16
        ▼
4. LatentDiT-S/2 Training (train.py + flow.py)
        │  PatchEmbed(p=2): (B, 4, 32, 32) -> (B, 256, 384) + 2D sin-cos pos embed
        │  Conditioning: c = MLP(Sinusoidal(t * 1000)) + Embedding(y in 0..38)
        │  12x AdaLNZeroBlock (6 heads, hidden_dim=384, mlp_ratio=4.0)
        │  FinalLayer (zero-init) + unpatchify -> predicted velocity (B, 4, 32, 32)
        │  Loss: MSE(v_theta(x_t, t, y), x_1 - x_0), t ~ logit_normal, WarmupEMA
        ▼
5. Inference / Sampling (flow.py + vae.py)
        │  25-step Euler ODE (batched CFG w=2.5, null_class=38) -> latent (B, 4, 32, 32)
        │  Divide by 0.18215 -> upcast to fp32 -> Frozen VAE Decoder -> RGB (B, 3, 256, 256)
        ▼
6. Downstream Evaluation (run_eval.py) & Serving (serve.py)
        ├── Gate 1 (VAE preservation), Gate 4 (class fidelity), Gate 5 (4-way utility)
        └── FastAPI POST /v1/images/generations -> base64 PNG
```

---

## 3. Key Design Decisions & Why They Were Made

1. **Pre-Encoded `fp16` Latent Cache (`orig + hflip`):** Running the frozen VAE encoder on every training step wastes >50% of GPU compute. Caching both original and horizontally flipped latents once (~890 MB on Drive) speeds up `DiT-S/2` training by `5–10×` while preserving flip augmentation (crucially, flipping in *pixel* space before encoding, because flipping a latent tensor is not equivalent to encoding a flipped image).
2. **`0.18215` Scaling & Forced `fp32` Decode:** `sd-vae-ft-mse` latents have higher variance than unit Gaussian; multiplying by `0.18215` normalizes latent std to `~1.0` for Flow Matching. Its config sets `force_upcast: true`, so `FrozenVAE.decode()` always casts to `torch.float32` to prevent `fp16` NaN/color artifacts.
3. **Warm-up EMA (`min(0.9999, (1 + n) / (10 + n))`):** A fixed `0.9999` decay leaves ~61% of EMA weights stuck at random initialization after 5,000 steps. Warm-up EMA tracks fast early progress and smoothly anneals to `0.9996+` by step 25,000.
4. **Auto Precision (`bf16` vs `fp16 + GradScaler`):** `train.py` checks `torch.cuda.is_bf16_supported()` at runtime so the exact same code runs natively in `bf16` on L4/A100 and safely in `fp16 + GradScaler` on T4.
5. **Serving Guardrails (`serve.py`):** Loads the generator and VAE once at startup, serializes GPU access with `asyncio.Lock` (preventing concurrent OOM), caps `n <= 4`, validates `size == "256x256"` and known class prompts (`400` on unknown), and supports `X-API-Key` + per-IP rate limiting.

---

## 4. Module-by-Module Map

| Module | Responsibility |
| :--- | :--- |
| `src/plant_disease_synth/dit.py` | `LatentDiT`, `AdaLNZeroBlock`, `PatchEmbed`, `FinalLayer`, 2D sin-cos embeddings |
| `src/plant_disease_synth/flow.py` | `FlowMatchingLoss` (`uniform` / `logit_normal`), batched CFG, `Euler` & `Heun` ODE samplers |
| `src/plant_disease_synth/vae.py` | `FrozenVAE` (`0.18215` scaling, `fp32` decode) and `precompute_latent_cache` |
| `src/plant_disease_synth/dataset.py` | SHA-256 deduplication, stratified splits, rare-class (`< 500`) detection, `LatentCacheDataset` |
| `src/plant_disease_synth/prepare_cache.py` | Resumable CLI to build `splits.json` and `latents_train.pt` |
| `src/plant_disease_synth/train.py` | `WarmupEMA`, auto AMP, resumable Drive checkpointing, `--benchmark-steps` profiler |
| `src/plant_disease_synth/classifier_utility.py` | Gate 1/4/5 metric helpers, multi-seed 95% CIs, inverse-frequency class weights, ResNet-18 builder |
| `src/plant_disease_synth/run_eval.py` | 1-command GPU runner for ResNet-18 judge fine-tuning, Gate 1 (VAE), and Gate 4 (class-fidelity) |
| `src/plant_disease_synth/serve.py` | OpenAI-shaped FastAPI `POST /v1/images/generations` service |
