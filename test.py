#!/usr/bin/env python3
"""
Inference script for trained EFFNet checkpoints.

Outputs one-row-per-subject prediction CSV.
"""

from __future__ import annotations

import argparse
from pathlib import Path
from typing import Dict, List

import pandas as pd
import torch
import torch.nn.functional as F
from torch.utils.data import DataLoader

from train import EFFNet, ECGDataset, collate_batch, load_records, load_test_folds_from_fold_dir


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Run EFFNet inference and export prediction CSV.")
    parser.add_argument("--label-path", type=Path, required=True, help="CSV with subject_id,label,gender")
    parser.add_argument("--median-path", type=Path, required=True, help="Directory containing .med")
    parser.add_argument("--feature-path", type=Path, required=True, help="Directory containing .txt features")
    parser.add_argument(
        "--fold-dir",
        type=Path,
        required=True,
        help="Directory containing fold*_subject_idlist.txt from scripts/split_cv_folds.py",
    )
    parser.add_argument(
        "--model-dir",
        type=Path,
        required=True,
        help="Directory containing trained checkpoints: fold_{i}_best_model.pth",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("predictions.csv"),
        help="Prediction CSV output path.",
    )
    parser.add_argument("--batch-size", type=int, default=128, help="Inference batch size.")
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    return parser.parse_args()


def predict_fold(model: EFFNet, loader: DataLoader, device: torch.device, fold_idx: int) -> List[Dict]:
    rows: List[Dict] = []
    model.eval()
    with torch.no_grad():
        for batch in loader:
            if batch is None:
                continue
            median, features, gender, _, subject_ids = batch
            median = median.to(device)
            features = features.to(device)
            gender = gender.to(device)

            logits, _ = model(median, features, gender)
            probs = F.softmax(logits, dim=1)[:, 1]
            preds = torch.argmax(logits, dim=1)

            for sid, pred, prob in zip(subject_ids, preds.cpu().tolist(), probs.cpu().tolist()):
                rows.append(
                    {
                        "subject_id": sid,
                        "fold": fold_idx,
                        "pred_label": int(pred),
                        "pred_prob": float(prob),
                    }
                )
    return rows


def main() -> None:
    args = parse_args()
    device = torch.device(args.device if torch.cuda.is_available() else "cpu")

    records = load_records(args.label_path, args.median_path, args.feature_path)
    test_folds = load_test_folds_from_fold_dir(records, args.fold_dir)
    args.output_csv.parent.mkdir(parents=True, exist_ok=True)

    all_rows: List[Dict] = []
    for fold_idx, test_records in enumerate(test_folds):
        ckpt_path = args.model_dir / f"fold_{fold_idx}_best_model.pth"
        if not ckpt_path.exists():
            raise FileNotFoundError(f"checkpoint not found: {ckpt_path}")

        model = EFFNet(class_num=2).to(device)
        checkpoint = torch.load(ckpt_path, map_location=device)
        model.load_state_dict(checkpoint["model_state_dict"])

        test_ds = ECGDataset(
            test_records,
            args.median_path,
            args.feature_path,
            is_train=False,
            random_shift_interval=50,
        )
        test_loader = DataLoader(
            test_ds,
            batch_size=args.batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_batch,
        )

        fold_rows = predict_fold(model, test_loader, device, fold_idx=fold_idx)
        print(f"Fold {fold_idx}: predicted {len(fold_rows)} subjects")
        all_rows.extend(fold_rows)

    # one subject one row
    dedup_rows: List[Dict] = []
    seen = set()
    duplicate_count = 0
    for row in all_rows:
        sid = row["subject_id"]
        if sid in seen:
            duplicate_count += 1
            continue
        seen.add(sid)
        dedup_rows.append(row)

    df = pd.DataFrame(dedup_rows).sort_values("subject_id")
    df.to_csv(args.output_csv, index=False)
    print(f"Saved prediction CSV: {args.output_csv}")
    print(f"Subjects: {len(df)}, duplicates_ignored: {duplicate_count}")


if __name__ == "__main__":
    main()
