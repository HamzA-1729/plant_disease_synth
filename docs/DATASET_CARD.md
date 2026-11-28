# Dataset Card: PlantVillage & PlantDoc Evaluation

## Primary Training Dataset: PlantVillage
- **License:** `CC0 1.0` (Public Domain Dedication — permits training, weight publication, and public/commercial API serving).
- **Scale & Format:** ~54,305 single-leaf RGB images at native `256×256` resolution across `38` crop-disease classes (14 crop species).
- **Class Imbalance:** Severe long-tail distribution (e.g., *Apple cedar rust*: ~275 images vs. *Tomato yellow leaf curl virus*: ~5,357 images). We define **rare classes** numerically as classes with **`< 500` training images**.
- **Split Hygiene:** Exact SHA-256 duplicate files are removed prior to stratified splitting (`80% train / 10% val / 10% test`). Both the generator and downstream classifiers train strictly on `train`; `val` and `test` remain 100% real and untouched.
- **Known Bias:** Detached leaves photographed against uniform studio/outdoor backgrounds; high in-domain accuracy does not imply real-world field generalization.

## Required Out-of-Distribution Field Evaluation: PlantDoc
- **Purpose:** Evaluates whether synthetic PlantVillage augmentation helps (or hurts) real-world field generalization.
- **Protocol:** Restricted strictly to classes shared between PlantDoc and PlantVillage, evaluated across ≥ 3 classifier seeds with 95% confidence intervals.
