# Plant Disease Synthesis: Latent DiT Flow Matching (`plant_disease_synth`)

[![Python 3.12+](https://img.shields.io/badge/python-3.12%2B-blue.svg)](https://www.python.org/)
[![PyTorch 2.5+](https://img.shields.io/badge/PyTorch-2.5%2B-EE4C2C.svg)](https://pytorch.org/)
[![Package Manager: uv](https://img.shields.io/badge/managed%20by-uv-DE5FE9.svg)](https://github.com/astral-sh/uv)
[![License: MIT](https://img.shields.io/badge/License-MIT-yellow.svg)](LICENSE)

A production-oriented **Latent Diffusion Transformer (`DiT-S/2`, ~32.5M params)** trained with **Continuous-Time Optimal Transport Flow Matching** to synthesize `256×256` RGB images of rare plant diseases from **PlantVillage (CC0 1.0, 38 classes)**, evaluated strictly on **downstream classifier utility** (including real field images from **PlantDoc**) and served behind an **OpenAI-shaped `POST /v1/images/generations` FastAPI endpoint**.

> **Provenance:** The `DiT` backbone, `FlowMatchingLoss`, and `Euler`/`Heun` ODE samplers are adapted directly from [`flow_matching_ddpm`](https://github.com/HamzA-1729/flow_matching_ddpm) (`v0.1.0`). **Only** the frozen `stabilityai/sd-vae-ft-mse` autoencoder is pretrained; the DiT, flow-matching training loop, warm-up EMA, evaluation suite, and serving API are built from scratch.

---

## Core Architecture & Pipeline

```text
PlantVillage 256x256 RGB (CC0 1.0, 38 classes, train split only)
       │
       ▼  Frozen sd-vae-ft-mse Encoder (scaled by 0.18215)
Cached fp16 Latents: (B, 4, 32, 32)  [orig + hflip, ~890 MB]
       │
       ▼  Latent DiT-S/2 (~32.5M params, patch_size=2 -> 256 tokens)
Optimal Transport Flow Matching (Euler/Heun, CFG null_class=38, Warm-up EMA)
       │
       ▼  Frozen sd-vae-ft-mse Decoder (fp32 upcast, divided by 0.18215)
Synthetic 256x256 RGB Rare-Class Leaves
       ├──► 4-Way Downstream Classifier Utility Eval (PlantVillage test + PlantDoc field)
       └──► FastAPI POST /v1/images/generations (OpenAI-shaped, b64_json PNG)
```

---

## Generated `256×256` RGB Rare-Class Samples (`DiT-S/2`, 25k Steps, 25 Euler Steps, CFG=2.5)

![DiT-S/2 25k-Step Samples](assets/dit_s_step25000_grid.png)

*Figure 1: 16 synthetic `256×256` RGB leaves (first 9 tiles = all 9 PlantVillage rare classes with `< 500` train images) generated from pure Gaussian noise using our from-scratch `32.5M` `LatentDiT-S/2` (25 Euler steps, `CFG=2.5`, `fp32` VAE decode).*

### Training & Pre-Registered Gate Results (NVIDIA L4/T4, `DiT-S/2` ~32.5M params)

* **PlantVillage Provenance:** `spMohanty/PlantVillage-Dataset` commit `7f7ecc7e1eaca78107e3affe7cb5abd9427e139a` (`38` classes, **`9` rare classes `< 500`**, **`21` exact SHA-256 duplicates removed**).
* **Gate 2 — Throughput (`DiT-S/2`, `bfloat16`, `batch_size=128`):** **`2.44 steps/s`** on NVIDIA L4 (`25,000` steps completed; velocity MSE `0.7729` → **`0.5702`**; Warm-up EMA `0.99964`).

| Gate | Pre-Registered Threshold | Measured Result | Status |
| :--- | :--- | :--- | :---: |
| **Gate 1 — VAE Lesion-Preservation** (`val`, `fp32` decode) | Overall drop $\le 2.0\text{ pp}$, Rare F1 drop $\le 5.0\text{ pp}$ | Overall: `98.93%` → `97.40%` (**`-1.53 pp`**)<br>Rare macro-F1: `98.07%` → `95.41%` (**`-2.66 pp`**) | **PASS** |
| **Gate 4 — Class-Fidelity** (`DiT-S/2` step `20k`, `8 × 38 = 304` images, `CFG=2.5`) | Overall top-1 $\ge 70.0\%$ | **Overall: `98.68%`** (`37/38` classes at `100%`; `Tomato___Early_blight` at `50%`)<br>**All 9 Rare Classes: `100.0%`** | **PASS** |

### Gate 5 — 4-Way Downstream Classifier Utility (`ResNet-18`, 3 Seeds `{42, 1337, 2024}`, 95% CIs)

| Condition | PlantVillage `test` Acc (`n=5,429`) | PlantVillage Rare Macro-F1 (`9` classes) | PlantDoc Field Acc (`n=228`) | PlantDoc Macro-F1 |
| :--- | :---: | :---: | :---: | :---: |
| **(a) Real-Only** | `0.9784 ± 0.0105` | `0.9728 ± 0.0105` | `0.1477 ± 0.0160` | `0.1079 ± 0.0184` |
| **(b) Class-Weighted Loss** | `0.9766 ± 0.0121` | `0.9499 ± 0.0202` | `0.1418 ± 0.0461` | `0.0970 ± 0.0291` |
| **(c) Classic Aug (Flips/Crops/Jitter)** | `0.9784 ± 0.0116` | `0.9555 ± 0.0183` | **`0.1930 ± 0.0430`** | **`0.1248 ± 0.0261`** |
| **(d) Classic Aug + `1,665` DiT-S/2 Synth** | **`0.9842 ± 0.0024`** | **`0.9738 ± 0.0090`** | `0.1608 ± 0.0160` | `0.1109 ± 0.0151` |

> **Honest Scientific Takeaway:**
> 1. **In-Domain (`PlantVillage test`):** Adding `1,665` synthetic rare-class leaves from `DiT-S/2` achieved the highest overall accuracy (`98.42% ± 0.24%`, ~4× tighter seed variance) and highest rare-class macro-F1 (`97.38% ± 0.90%`, `+1.83 pp` over classic aug alone), though CIs overlap with `a_real_only` near the 98% ceiling.
> 2. **Out-of-Distribution Field Photos (`PlantDoc`):** All models dropped from `~98%` to `14%–19%`, and **classic augmentation (`19.30%`) outperformed synthetic augmentation (`16.08%`)**. Because `DiT-S/2` trains on PlantVillage's lab-background images, synthetic data reinforces in-domain rare classes but **cannot solve domain shift** to messy outdoor field backgrounds.

---

## Pre-Registered Evaluation Protocol & Pass/Fail Gates

To avoid cherry-picking visual grids, all gates are locked prior to GPU training:

1. **Gate 1 — VAE Lesion-Preservation:** A classifier trained on real PlantVillage `train` leaves is evaluated on raw vs. VAE-reconstructed `val` leaves (`fp32` decode). **Pass:** overall accuracy drop $\le 2.0\text{ pp}$ and rare-class (`< 500` train images) macro-F1 drop $\le 5.0\text{ pp}$.
2. **Gate 2 — 200-Step GPU Throughput Benchmark:** Measure actual steps/sec on the assigned Colab Pro GPU (`bf16` on L4/A100, `fp16 + GradScaler` on T4) before locking the step budget.
3. **Gate 3 — Logit-Normal vs. Uniform Ablation (`DiT-XS/2`, 5k steps):** Compare SD3 logit-normal timestep sampling against uniform $t \sim \mathcal{U}[0, 1]$ before launching `DiT-S/2`.
4. **Gate 4 — Class-Fidelity Check:** A real-trained classifier must recognize generated images as their requested class with $\ge 70\%$ overall top-1 accuracy (with full 38-class per-class breakdown).
5. **Gate 5 — 4-Way Downstream Utility (3+ Seeds, 95% CIs):** Compare **(a) Real-only**, **(b) Class-weighted loss / oversampling**, **(c) Classic flips/crops**, and **(d) Classic aug + Flow-Matching synthetic rare-class images** on held-out **PlantVillage `test`** and **PlantDoc field images** (shared classes only). Negative or neutral results are reported honestly.

---

## Repository Structure

> For a full system blueprint (all models, parameter counts, tensor shapes, and design decisions), see **[ARCHITECTURE.md](ARCHITECTURE.md)**, **[docs/MODEL_CARD.md](docs/MODEL_CARD.md)**, and **[docs/DATASET_CARD.md](docs/DATASET_CARD.md)**.

```text
plant_disease_synth/
├── README.md
├── ARCHITECTURE.md                  # Full system blueprint, model inventory & tensor flow
├── LICENSE
├── CONTRIBUTING.md
├── CITATION.cff
├── .pre-commit-config.yaml
├── pyproject.toml
├── Dockerfile
├── assets/
│   └── dit_s_step25000_grid.png     # 25k-step DiT-S/2 256x256 rare-class sample grid
├── configs/
│   ├── dit_xs.yaml                  # ~9.8M smoke-test & ablation config
│   └── dit_s.yaml                   # ~32.5M main production config
├── docs/
│   ├── MODEL_CARD.md
│   └── DATASET_CARD.md
├── notebooks/
│   └── colab_train.ipynb            # Thin Colab Pro launcher only
├── src/plant_disease_synth/
│   ├── __init__.py
│   ├── dit.py                       # Latent DiT with AdaLN-Zero (adapted from P1 v0.1.0)
│   ├── flow.py                      # FlowMatchingLoss (uniform/logit-normal) & Euler/Heun/CFG
│   ├── vae.py                       # Frozen sd-vae-ft-mse wrapper (0.18215 scale, fp32 decode)
│   ├── dataset.py                   # SHA-256 deduplicated splits & LatentCacheDataset
│   ├── prepare_cache.py             # Resumable CLI for splits & fp16 VAE latent caching
│   ├── train.py                     # Auto bf16/fp16+GradScaler, WarmupEMA, Drive resume
│   ├── classifier_utility.py        # VAE gate, class-fidelity check, multi-seed CI utilities
│   ├── run_eval.py                  # 1-command GPU runner for Gates 1 & 4
│   └── serve.py                     # OpenAI-shaped /v1/images/generations FastAPI server
└── tests/                           # Fast CPU unit tests
```

---

## Quickstart & Serving

```bash
uv sync
uv run pytest -v -m "not slow"
```

### OpenAI-Shaped Image Generation API (`POST /v1/images/generations`)
```bash
curl -X POST http://localhost:8000/v1/images/generations \
  -H "Content-Type: application/json" \
  -H "X-API-Key: $PLANT_SYNTH_API_KEY" \
  -d '{
    "model": "plant-disease-dit-s2",
    "prompt": "apple cedar apple rust",
    "n": 2,
    "size": "256x256",
    "steps": 25,
    "cfg_scale": 2.5,
    "seed": 42
  }'
```

---

## References
1. **DiT:** Peebles & Xie (2022), *Scalable Diffusion Models with Transformers* ([arXiv:2212.09748](https://arxiv.org/abs/2212.09748))
2. **Flow Matching:** Lipman et al. (2022 / ICLR 2023), *Flow Matching for Generative Modeling* ([arXiv:2210.02747](https://arxiv.org/abs/2210.02747))
3. **SD3 (Logit-Normal Timestep Sampling):** Esser et al. (2024), *Scaling Rectified Flow Transformers* ([arXiv:2403.03206](https://arxiv.org/abs/2403.03206))
4. **PlantVillage:** Hughes & Salathé (2015), *An open access repository of images on plant health* ([arXiv:1511.08060](https://arxiv.org/abs/1511.08060))
5. **PlantDoc:** Singh et al. (2020), *PlantDoc: A Dataset for Visual Plant Disease Detection* ([arXiv:1911.10317](https://arxiv.org/abs/1911.10317))
