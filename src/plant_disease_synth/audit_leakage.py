"""Audit 1: Same-leaf / near-duplicate leakage audit across PlantVillage train/val/test splits.

Checks:
1. Filename / UUID inspection (verifies whether UUIDs are per-image or shared across splits).
2. Within-class ResNet-18 embedding cosine similarity between test/val and train images,
   reporting the fraction of test images with nearest-neighbor similarity >= 0.92, 0.95, 0.98
   and saving top cross-split pairs for visual calibration.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path

import torch
import torch.nn as nn
import torch.nn.functional as F
from PIL import Image
from torch.utils.data import DataLoader, Dataset
from torchvision import transforms
from torchvision.models import ResNet18_Weights, resnet18


class _ImgList(Dataset):
    def __init__(self, root: Path, records: list[dict]) -> None:
        self.root = root
        self.records = records
        self.tf = transforms.Compose(
            [
                transforms.Resize((224, 224)),
                transforms.ToTensor(),
                transforms.Normalize([0.485, 0.456, 0.406], [0.229, 0.224, 0.225]),
            ]
        )

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int) -> tuple[torch.Tensor, int]:
        rec = self.records[idx]
        img = Image.open(self.root / rec["path"]).convert("RGB")
        return self.tf(img), int(rec["label"])


@torch.no_grad()
def _extract_embeddings(
    root: Path, records: list[dict], batch_size: int, device: torch.device
) -> tuple[torch.Tensor, torch.Tensor]:
    backbone = resnet18(weights=ResNet18_Weights.DEFAULT)
    backbone.fc = nn.Identity()
    backbone = backbone.to(device).eval()

    loader = DataLoader(_ImgList(root, records), batch_size=batch_size, shuffle=False, num_workers=2)
    embs, labels = [], []
    for imgs, lbls in loader:
        feat = F.normalize(backbone(imgs.to(device)), dim=-1).cpu()
        embs.append(feat)
        labels.append(lbls)
    return torch.cat(embs, dim=0), torch.cat(labels, dim=0)


def inspect_filename_uuids(splits: dict) -> dict[str, int]:
    """Check whether filename UUID prefixes repeat across train and test splits."""
    def _prefix(p: str) -> str:
        name = Path(p).name
        return name.split("___")[0] if "___" in name else name.split("_")[0]

    train_p = {_prefix(r["path"]) for r in splits["splits"]["train"]}
    test_p = {_prefix(r["path"]) for r in splits["splits"]["test"]}
    return {
        "unique_train_prefixes": len(train_p),
        "unique_test_prefixes": len(test_p),
        "shared_prefixes_train_test": len(train_p & test_p),
    }


def main() -> None:
    parser = argparse.ArgumentParser(description="Audit 1: Same-leaf leakage check on splits.json.")
    parser.add_argument("--image-root", type=Path, required=True)
    parser.add_argument("--splits-json", type=Path, required=True)
    parser.add_argument("--output-json", type=Path, required=True)
    parser.add_argument("--batch-size", type=int, default=128)
    args = parser.parse_args()

    splits = json.loads(args.splits_json.read_text(encoding="utf-8"))
    uuid_stats = inspect_filename_uuids(splits)
    print("Filename UUID stats:", uuid_stats, flush=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    train_recs = splits["splits"]["train"]
    test_recs = splits["splits"]["test"]

    train_emb, train_lbl = _extract_embeddings(args.image_root, train_recs, args.batch_size, device)
    test_emb, test_lbl = _extract_embeddings(args.image_root, test_recs, args.batch_size, device)

    max_sims: list[float] = []
    top_pairs: list[dict] = []

    for cid in range(splits["num_classes"]):
        tr_idx = (train_lbl == cid).nonzero(as_tuple=True)[0]
        te_idx = (test_lbl == cid).nonzero(as_tuple=True)[0]
        if len(tr_idx) == 0 or len(te_idx) == 0:
            continue
        sims = test_emb[te_idx] @ train_emb[tr_idx].T  # (N_te, N_tr)
        best_sim, best_j = sims.max(dim=1)
        for i_local, (s_val, j_local) in enumerate(zip(best_sim.tolist(), best_j.tolist())):
            max_sims.append(s_val)
            if s_val >= 0.95:
                top_pairs.append(
                    {
                        "sim": round(s_val, 4),
                        "test_path": test_recs[int(te_idx[i_local])]["path"],
                        "train_path": train_recs[int(tr_idx[j_local])]["path"],
                    }
                )

    sims_t = torch.tensor(max_sims)
    report = {
        "uuid_stats": uuid_stats,
        "num_test_checked": len(max_sims),
        "median_1nn_sim": float(sims_t.median().item()),
        "p95_1nn_sim": float(sims_t.quantile(0.95).item()),
        "frac_ge_092": float((sims_t >= 0.92).float().mean().item()),
        "frac_ge_095": float((sims_t >= 0.95).float().mean().item()),
        "frac_ge_098": float((sims_t >= 0.98).float().mean().item()),
        "top_pairs_sample": sorted(top_pairs, key=lambda x: -x["sim"])[:20],
    }
    args.output_json.parent.mkdir(parents=True, exist_ok=True)
    args.output_json.write_text(json.dumps(report, indent=2), encoding="utf-8")
    print(json.dumps({k: v for k, v in report.items() if k != "top_pairs_sample"}, indent=2), flush=True)


if __name__ == "__main__":
    main()
