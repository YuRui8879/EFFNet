#!/usr/bin/env python3
"""
Standalone training script for EFFNet.

This script does not depend on `code/` or `project.json`.
Required label columns: subject_id, label, gender
"""

from __future__ import annotations

import argparse
import json
import random
from dataclasses import dataclass
from pathlib import Path
from typing import Dict, List, Optional, Sequence, Tuple

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from torch.utils.data import DataLoader, Dataset

from dbtools import loadgirtxt, loadmedian


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


class BaseConv(nn.Module):
    def __init__(
        self,
        in_channels: int = 1,
        out_channels: int = 16,
        kernel_size: int = 9,
        stride: int = 1,
        padding: int = 4,
        layer_idx: int = 0,
    ):
        super().__init__()
        self.conv1 = nn.Conv1d(12 * in_channels, 12 * out_channels, kernel_size, stride, padding)
        self.bn1 = nn.BatchNorm1d(12 * out_channels)
        self.conv2 = nn.Conv1d(12 * out_channels, out_channels, 9, 1, 4)
        self.bn2 = nn.BatchNorm1d(out_channels)
        self.relu = nn.ReLU()
        self.sigmoid = nn.Sigmoid()
        self.layer_idx = layer_idx
        self.out_channels = out_channels

    def forward(self, median: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        feature = feature.view(-1, 1, 12, 1)
        x = self.sigmoid(median).unsqueeze(2)
        x = x * feature
        x = x.view(-1, 12 * self.out_channels, int(500 / self.layer_idx))
        x = self.conv1(x)
        x = self.bn1(x)
        x = self.relu(x)
        x = self.conv2(x)
        x = self.bn2(x)
        x = x + median
        x = self.relu(x)
        return x


class Branch(nn.Module):
    def __init__(self, out_channels: int = 32):
        super().__init__()
        self.conv0 = nn.Conv1d(1, out_channels, 71, 1, 35)
        self.relu = nn.ReLU()
        self.conv1 = BaseConv(out_channels, out_channels, layer_idx=1)
        self.conv2 = BaseConv(out_channels, out_channels, layer_idx=2)
        self.conv3 = BaseConv(out_channels, out_channels, layer_idx=4)
        self.conv4 = BaseConv(out_channels, out_channels, layer_idx=8)
        self.conv5 = BaseConv(out_channels, out_channels, layer_idx=16)
        self.out_channels = out_channels
        self.maxpool = nn.MaxPool1d(2)
        self.adaptivepool = nn.AdaptiveAvgPool1d(1)

    def forward(self, median: torch.Tensor, feature: torch.Tensor) -> torch.Tensor:
        median = self.relu(self.conv0(median))
        x = self.conv1(median, feature)
        x = self.maxpool(x)
        x = self.conv2(x, feature)
        x = self.maxpool(x)
        x = self.conv3(x, feature)
        x = self.maxpool(x)
        x = self.conv4(x, feature)
        x = self.maxpool(x)
        x = self.conv5(x, feature)
        x = self.adaptivepool(x)
        x = x.view(-1, self.out_channels)
        return x


class MoeLayer(nn.Module):
    def __init__(self, input_dim: int, expert_dim: int, num_experts: int, num_selected_experts: int):
        super().__init__()
        self.expert_dim = expert_dim
        self.num_experts = num_experts
        self.num_selected_experts = num_selected_experts
        self.experts = nn.ModuleList([nn.Linear(input_dim, expert_dim) for _ in range(num_experts)])
        self.gate = nn.Linear(input_dim, num_experts)

    def forward(self, x: torch.Tensor, mask: Optional[torch.Tensor] = None) -> Tuple[torch.Tensor, torch.Tensor]:
        batch_size = x.size(0)
        gate_scores = self.gate(x)
        if mask is not None:
            gate_scores = gate_scores * mask + 1e-10
        gate_probs = F.softmax(gate_scores, dim=-1)
        topk_gate_probs, topk_indices = torch.topk(gate_probs, self.num_selected_experts, dim=-1)
        output = torch.zeros(batch_size, self.expert_dim, device=x.device)

        for i in range(self.num_selected_experts):
            expert_weight = topk_gate_probs[:, i].unsqueeze(-1)
            expert_idx_list = topk_indices[:, i].tolist()
            expert_outputs = torch.stack([self.experts[idx](x[j]) for j, idx in enumerate(expert_idx_list)])
            output += expert_weight * expert_outputs
        return output, gate_probs


class EFFNet(nn.Module):
    def __init__(self, class_num: int = 2):
        super().__init__()
        self.branch_num = 12
        self.out_channels = 16
        self.experts = 24
        self.fc1 = MoeLayer(self.out_channels * 12, self.out_channels, self.experts, 8)
        self.fc2 = nn.Linear(self.out_channels, class_num)
        self.relu = nn.ReLU()
        self.branches = nn.ModuleList([Branch(self.out_channels) for _ in range(self.branch_num)])
        self.lead_idx = np.array(
            [
                [10, 22, 34, 58, 82, 106, 130, 142, 154, 166, 178, 190],
                [11, 23, 35, 59, 83, 107, 131, 143, 155, 167, 179, 191],
                [12, 24, 36, 60, 84, 108, 132, 144, 156, 168, 180, 192],
                [13, 25, 37, 61, 85, 109, 133, 145, 157, 169, 181, 193],
                [14, 26, 38, 62, 86, 110, 134, 146, 158, 170, 182, 194],
                [15, 27, 39, 63, 87, 111, 135, 147, 159, 171, 183, 195],
                [16, 28, 40, 64, 88, 112, 136, 148, 160, 172, 184, 196],
                [17, 29, 41, 65, 89, 113, 137, 149, 161, 173, 185, 197],
                [18, 30, 42, 66, 90, 114, 138, 150, 162, 174, 186, 198],
                [19, 31, 43, 67, 91, 115, 139, 151, 163, 175, 187, 199],
                [20, 32, 44, 68, 92, 116, 140, 152, 164, 176, 188, 200],
                [21, 33, 45, 69, 93, 117, 141, 153, 165, 177, 189, 201],
            ]
        )

    def forward(
        self, median: torch.Tensor, features: torch.Tensor, gender: torch.Tensor
    ) -> Tuple[torch.Tensor, torch.Tensor]:
        gender = gender.view(-1)
        mask = torch.ones((median.size(0), self.experts), device=median.device)
        mask[gender == 1, 0:10] = 0
        mask[gender == 0, 10:20] = 0

        out = []
        for i, branch in enumerate(self.branches):
            out.append(branch(median[:, i, :].unsqueeze(1), features[:, self.lead_idx[i]]))
        out = torch.cat(out, dim=1)
        out, gate_dist = self.fc1(out, mask)
        out = self.relu(out)
        out = self.fc2(out)
        return out, gate_dist


class MaskLoss(nn.Module):
    def __init__(self, num_experts: int = 24, lambda_lb: float = 0.1):
        super().__init__()
        self.cross_func = nn.CrossEntropyLoss()
        self.num_experts = num_experts
        self.lambda_lb = lambda_lb

    def forward(self, output: torch.Tensor, target: torch.Tensor, gate_dist: torch.Tensor) -> torch.Tensor:
        cross_loss = self.cross_func(output, target)
        expert_counts = gate_dist.sum(dim=0)
        expert_probs = expert_counts / expert_counts.sum()
        uniform_probs = torch.ones_like(expert_probs) / self.num_experts
        load_balancing_loss = F.kl_div(expert_probs.log(), uniform_probs, reduction="batchmean")
        return cross_loss + self.lambda_lb * load_balancing_loss


def remove_outline(data: np.ndarray) -> np.ndarray:
    out = np.zeros_like(data)
    for lead in range(data.shape[0]):
        cond1 = np.max(np.abs(np.diff(data[lead]))) < 1000
        cond2 = np.abs(np.max(data[lead]) - np.min(data[lead])) < 5000
        if cond1 and cond2:
            out[lead] = data[lead]
        else:
            out[lead] = np.full_like(data[lead], 1e-6)
    return out


def zscore(data: np.ndarray) -> np.ndarray:
    return (data - np.mean(data, axis=1, keepdims=True)) / (np.std(data, axis=1, keepdims=True) + 1e-6)


def preprocess_median(data: np.ndarray) -> torch.Tensor:
    data = remove_outline(data)
    data = zscore(data)
    return torch.tensor(data, dtype=torch.float32)


def random_shift(signal: torch.Tensor, interval: int = 50) -> torch.Tensor:
    # Keep the same behavior as the original implementation.
    if random.random() > 0.5:
        random_shift_value = random.randint(-interval, interval)
        out = torch.roll(signal, random_shift_value)
        if random_shift_value > 0:
            out[:, :random_shift_value] = 0
        else:
            out[:, random_shift_value:] = 0
        return out
    return signal


@dataclass
class SampleRecord:
    subject_id: str
    label: int
    gender: int


def normalize_subject_id(subject_id: object) -> str:
    if pd.isna(subject_id):
        return ""
    s = str(subject_id).strip()
    if not s:
        return ""
    if ":" in s:
        s = s.split(":", 1)[1].strip()
    if s.lower().endswith(".med") or s.lower().endswith(".txt"):
        s = Path(s).stem
    return s


def load_records(label_path: Path, median_path: Path, feature_path: Path) -> List[SampleRecord]:
    if not label_path.exists():
        raise FileNotFoundError(f"label csv not found: {label_path}")
    if not median_path.exists() or not median_path.is_dir():
        raise FileNotFoundError(f"median path not found: {median_path}")
    if not feature_path.exists() or not feature_path.is_dir():
        raise FileNotFoundError(f"feature path not found: {feature_path}")

    df = pd.read_csv(label_path)
    required = {"subject_id", "label", "gender"}
    if not required.issubset(set(df.columns)):
        raise ValueError("label csv must contain columns: subject_id,label,gender")

    records: List[SampleRecord] = []
    seen = set()
    for _, row in df.iterrows():
        sid = normalize_subject_id(row["subject_id"])
        if not sid or sid in seen:
            continue
        try:
            label = int(round(float(row["label"])))
            gender = int(round(float(row["gender"])))
        except Exception:
            continue
        if gender not in (0, 1):
            continue
        if not (median_path / f"{sid}.med").exists():
            continue
        if not (feature_path / f"{sid}.txt").exists():
            continue
        seen.add(sid)
        records.append(SampleRecord(subject_id=sid, label=label, gender=gender))

    if not records:
        raise ValueError("no valid samples after matching label.csv with median/feature files")
    return records


def _extract_fold_index(path: Path) -> int:
    stem = path.stem
    digits = "".join(ch for ch in stem if ch.isdigit())
    if not digits:
        return 10**9
    return int(digits)


def load_test_folds_from_fold_dir(
    records: Sequence[SampleRecord],
    fold_dir: Path,
) -> List[List[SampleRecord]]:
    if not fold_dir.exists() or not fold_dir.is_dir():
        raise FileNotFoundError(f"fold_dir not found: {fold_dir}")

    fold_files = sorted(fold_dir.glob("fold*_subject_idlist.txt"), key=_extract_fold_index)
    if not fold_files:
        raise ValueError(f"no fold*_subject_idlist.txt found in {fold_dir}")

    record_map = {r.subject_id: r for r in records}
    fold_test_records: List[List[SampleRecord]] = []
    used_subject_ids = set()

    for idx, fold_file in enumerate(fold_files):
        one_fold_records: List[SampleRecord] = []
        with fold_file.open("r", encoding="utf-8-sig") as f:
            for line in f:
                sid = normalize_subject_id(line.strip())
                if sid and sid in record_map:
                    one_fold_records.append(record_map[sid])
                    used_subject_ids.add(sid)
        if not one_fold_records:
            raise ValueError(f"fold {idx} has no valid subjects after matching label/med/feature.")
        fold_test_records.append(one_fold_records)

    unmatched = len(record_map) - len(used_subject_ids)
    if unmatched > 0:
        print(f"[Warn] {unmatched} samples in label.csv are not present in fold files, ignored.")

    return fold_test_records


def split_records_from_fold_dir(
    records: Sequence[SampleRecord],
    fold_dir: Path,
    train_rate: float,
    valid_rate: float,
) -> List[Dict[str, List[SampleRecord]]]:
    if train_rate + valid_rate >= 1:
        raise ValueError("train_rate + valid_rate must be < 1")
    if valid_rate <= 0:
        raise ValueError("valid_rate must be > 0")
    fold_test_records = load_test_folds_from_fold_dir(records, fold_dir)

    fold_sets: List[Dict[str, List[SampleRecord]]] = []
    for i in range(len(fold_test_records)):
        test_records = fold_test_records[i]
        train_pool = []
        for j in range(len(fold_test_records)):
            if j != i:
                train_pool.extend(fold_test_records[j])

        split_idx = int(len(train_pool) * train_rate)
        train_records = train_pool[:split_idx]
        valid_records = train_pool[split_idx:]
        if len(train_records) == 0 or len(valid_records) == 0:
            raise ValueError(
                f"fold {i} has empty train/valid split. "
                f"Adjust train_rate or check fold files."
            )

        fold_sets.append(
            {
                "train": train_records,
                "valid": valid_records,
                "test": test_records,
            }
        )

    return fold_sets


class ECGDataset(Dataset):
    def __init__(
        self,
        records: Sequence[SampleRecord],
        median_path: Path,
        feature_path: Path,
        is_train: bool,
        random_shift_interval: int,
    ):
        self.records = list(records)
        self.median_path = median_path
        self.feature_path = feature_path
        self.is_train = is_train
        self.random_shift_interval = random_shift_interval

    def __len__(self) -> int:
        return len(self.records)

    def __getitem__(self, idx: int):
        rec = self.records[idx]
        median = loadmedian(str(self.median_path / rec.subject_id))
        _, features = loadgirtxt(str(self.feature_path / rec.subject_id))
        if median is None or features is None:
            return None

        median = preprocess_median(median)
        features = torch.tensor(features, dtype=torch.float32)
        features[features <= 0] = 1
        features[features > 10000] = 10000
        gender = torch.tensor(rec.gender, dtype=torch.long)
        label = torch.tensor(rec.label, dtype=torch.long)

        if self.is_train:
            median = random_shift(median, self.random_shift_interval)

        return median, features, gender, label, rec.subject_id


def collate_batch(batch):
    batch = [x for x in batch if x is not None]
    if not batch:
        return None
    median, features, gender, label, subject_id = zip(*batch)
    return (
        torch.stack(median),
        torch.stack(features),
        torch.stack(gender),
        torch.stack(label),
        list(subject_id),
    )


def binary_metrics(y_true: Sequence[int], y_pred: Sequence[int]) -> Dict[str, float]:
    y_true = np.array(y_true, dtype=np.int64)
    y_pred = np.array(y_pred, dtype=np.int64)
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
    }


def run_one_epoch(
    model: EFFNet,
    loader: DataLoader,
    criterion: MaskLoss,
    device: torch.device,
    optimizer: Optional[torch.optim.Optimizer] = None,
) -> Dict[str, float]:
    is_train = optimizer is not None
    model.train(is_train)

    total_loss = 0.0
    total_size = 0
    all_true: List[int] = []
    all_pred: List[int] = []

    for batch in loader:
        if batch is None:
            continue
        median, features, gender, label, _ = batch
        median = median.to(device)
        features = features.to(device)
        gender = gender.to(device)
        label = label.to(device)

        with torch.set_grad_enabled(is_train):
            output, gate_dist = model(median, features, gender)
            loss = criterion(output, label, gate_dist)
            if is_train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        pred = torch.argmax(output, dim=1)
        bsz = int(label.shape[0])
        total_loss += float(loss.item()) * bsz
        total_size += bsz
        all_true.extend(label.detach().cpu().tolist())
        all_pred.extend(pred.detach().cpu().tolist())

    if total_size == 0:
        raise RuntimeError("all batches are empty, check data files")

    metrics = binary_metrics(all_true, all_pred)
    metrics["loss"] = total_loss / total_size
    return metrics


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Train EFFNet with median + feature inputs.")
    parser.add_argument("--label-path", type=Path, required=True, help="CSV with subject_id,label,gender")
    parser.add_argument("--median-path", type=Path, required=True, help="Directory containing .med")
    parser.add_argument("--feature-path", type=Path, required=True, help="Directory containing .txt features")
    parser.add_argument(
        "--fold-dir",
        type=Path,
        required=True,
        help="Directory containing fold*_subject_idlist.txt from scripts/split_cv_folds.py",
    )
    parser.add_argument("--output-dir", type=Path, default=Path("runs"), help="Output directory")

    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--learning-rate", type=float, default=1e-4)
    parser.add_argument("--train-batch-size", type=int, default=64)
    parser.add_argument("--valid-batch-size", type=int, default=64)
    parser.add_argument("--train-rate", type=float, default=0.8)
    parser.add_argument("--valid-rate", type=float, default=0.1)
    parser.add_argument("--t-max", type=int, default=20)
    parser.add_argument("--patience", type=int, default=5)
    parser.add_argument("--random-shift-interval", type=int, default=50)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--num-workers", type=int, default=0)
    parser.add_argument("--device", type=str, default="cuda")
    parser.add_argument("--dry-run", action="store_true")
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    set_seed(args.seed)

    device = torch.device(args.device if torch.cuda.is_available() else "cpu")
    args.output_dir.mkdir(parents=True, exist_ok=True)

    records = load_records(args.label_path, args.median_path, args.feature_path)
    fold_sets = split_records_from_fold_dir(records, args.fold_dir, args.train_rate, args.valid_rate)
    print(f"Using predefined folds from: {args.fold_dir}")

    print(f"Loaded samples: {len(records)}")
    for i, fold in enumerate(fold_sets):
        print(
            f"Fold {i}: train={len(fold['train'])}, valid={len(fold['valid'])}, test={len(fold['test'])}"
        )

    if args.dry_run:
        return

    summary = {"folds": []}

    for fold_idx, fold in enumerate(fold_sets):
        print(f"\n==== Fold {fold_idx} ====")
        model = EFFNet(class_num=2).to(device)
        criterion = MaskLoss(num_experts=24, lambda_lb=0.1).to(device)
        optimizer = torch.optim.Adam(model.parameters(), lr=args.learning_rate)
        scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=args.t_max)

        train_ds = ECGDataset(
            fold["train"], args.median_path, args.feature_path, is_train=True, random_shift_interval=args.random_shift_interval
        )
        valid_ds = ECGDataset(
            fold["valid"], args.median_path, args.feature_path, is_train=False, random_shift_interval=args.random_shift_interval
        )

        train_loader = DataLoader(
            train_ds,
            batch_size=args.train_batch_size,
            shuffle=True,
            num_workers=args.num_workers,
            collate_fn=collate_batch,
        )
        valid_loader = DataLoader(
            valid_ds,
            batch_size=args.valid_batch_size,
            shuffle=False,
            num_workers=args.num_workers,
            collate_fn=collate_batch,
        )
        best_valid_loss = float("inf")
        no_improve = 0
        best_epoch = -1
        best_ckpt = args.output_dir / f"fold_{fold_idx}_best_model.pth"
        fold_history = []

        for epoch in range(1, args.epochs + 1):
            train_metrics = run_one_epoch(model, train_loader, criterion, device, optimizer=optimizer)
            valid_metrics = run_one_epoch(model, valid_loader, criterion, device, optimizer=None)
            scheduler.step()

            fold_history.append({"epoch": epoch, "train": train_metrics, "valid": valid_metrics})
            print(
                f"Epoch {epoch:03d} | "
                f"train_loss={train_metrics['loss']:.5f} valid_loss={valid_metrics['loss']:.5f} "
                f"train_f1={train_metrics['f1']:.4f} valid_f1={valid_metrics['f1']:.4f}"
            )

            if valid_metrics["loss"] < best_valid_loss:
                best_valid_loss = valid_metrics["loss"]
                no_improve = 0
                best_epoch = epoch
                torch.save(
                    {
                        "epoch": epoch,
                        "model_state_dict": model.state_dict(),
                        "optimizer_state_dict": optimizer.state_dict(),
                        "best_valid_loss": best_valid_loss,
                    },
                    best_ckpt,
                )
            else:
                no_improve += 1
                if no_improve >= args.patience:
                    print(f"Early stopping at epoch {epoch} (patience={args.patience})")
                    break

        print(
            f"Fold {fold_idx} saved best model: {best_ckpt} "
            f"(best_epoch={best_epoch}, best_valid_loss={best_valid_loss:.6f})"
        )

        fold_result = {
            "fold": fold_idx,
            "best_epoch": best_epoch,
            "best_valid_loss": best_valid_loss,
            "history": fold_history,
        }
        summary["folds"].append(fold_result)

        with (args.output_dir / f"fold_{fold_idx}_history.json").open("w", encoding="utf-8") as f:
            json.dump(fold_result, f, indent=2)

    with (args.output_dir / "summary.json").open("w", encoding="utf-8") as f:
        json.dump(summary, f, indent=2)

    mean_best_valid_loss = float(np.mean([fd["best_valid_loss"] for fd in summary["folds"]]))
    print("\n==== Training Finished ====")
    print(f"Mean best valid loss: {mean_best_valid_loss:.6f}")
    print(f"Saved summary: {args.output_dir / 'summary.json'}")


if __name__ == "__main__":
    main()
