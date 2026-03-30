#!/usr/bin/env python3
"""
Evaluate prediction CSV against label CSV.
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import pandas as pd

from train import normalize_subject_id


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(description="Evaluate prediction CSV metrics.")
    parser.add_argument("--prediction-csv", type=Path, required=True, help="Prediction CSV from test.py")
    parser.add_argument("--label-path", type=Path, required=True, help="Label CSV with subject_id,label")
    parser.add_argument("--output-json", type=Path, default=None, help="Optional metrics JSON output path")
    parser.add_argument(
        "--threshold",
        type=float,
        default=0.5,
        help="Threshold for pred_prob to pred_label when pred_label is absent.",
    )
    return parser.parse_args()


def confusion_counts(y_true: np.ndarray, y_pred: np.ndarray) -> Tuple[int, int, int, int]:
    tp = int(np.sum((y_true == 1) & (y_pred == 1)))
    tn = int(np.sum((y_true == 0) & (y_pred == 0)))
    fp = int(np.sum((y_true == 0) & (y_pred == 1)))
    fn = int(np.sum((y_true == 1) & (y_pred == 0)))
    return tp, tn, fp, fn


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> Dict[str, float]:
    tp, tn, fp, fn = confusion_counts(y_true, y_pred)
    precision = tp / (tp + fp + 1e-8)
    recall = tp / (tp + fn + 1e-8)
    f1 = 2 * precision * recall / (precision + recall + 1e-8)
    acc = (tp + tn) / max(len(y_true), 1)
    return {
        "accuracy": float(acc),
        "precision": float(precision),
        "recall": float(recall),
        "f1": float(f1),
        "tp": tp,
        "tn": tn,
        "fp": fp,
        "fn": fn,
    }


def auc_rank(y_true: np.ndarray, y_score: np.ndarray) -> float:
    # Mann-Whitney U implementation without sklearn dependency.
    y_true = y_true.astype(np.int64)
    y_score = y_score.astype(np.float64)
    pos = np.sum(y_true == 1)
    neg = np.sum(y_true == 0)
    if pos == 0 or neg == 0:
        return float("nan")

    order = np.argsort(y_score)
    ranks = np.empty_like(order, dtype=np.float64)
    ranks[order] = np.arange(1, len(y_score) + 1, dtype=np.float64)
    sum_pos = np.sum(ranks[y_true == 1])
    auc = (sum_pos - pos * (pos + 1) / 2.0) / (pos * neg)
    return float(auc)


def main() -> None:
    args = parse_args()
    if not args.prediction_csv.exists():
        raise FileNotFoundError(f"prediction csv not found: {args.prediction_csv}")
    if not args.label_path.exists():
        raise FileNotFoundError(f"label csv not found: {args.label_path}")

    pred = pd.read_csv(args.prediction_csv)
    label = pd.read_csv(args.label_path)

    if "subject_id" not in pred.columns:
        raise ValueError("prediction csv must contain subject_id")
    if "subject_id" not in label.columns or "label" not in label.columns:
        raise ValueError("label csv must contain subject_id,label")

    pred = pred.copy()
    label = label.copy()
    pred["subject_id"] = pred["subject_id"].map(normalize_subject_id)
    label["subject_id"] = label["subject_id"].map(normalize_subject_id)
    label["label"] = pd.to_numeric(label["label"], errors="coerce")
    label = label.dropna(subset=["subject_id", "label"])
    label["label"] = label["label"].round().astype(int)

    if "pred_label" not in pred.columns:
        if "pred_prob" not in pred.columns:
            raise ValueError("prediction csv must contain pred_label or pred_prob")
        pred["pred_prob"] = pd.to_numeric(pred["pred_prob"], errors="coerce")
        pred = pred.dropna(subset=["pred_prob"])
        pred["pred_label"] = (pred["pred_prob"] >= args.threshold).astype(int)
    else:
        pred["pred_label"] = pd.to_numeric(pred["pred_label"], errors="coerce")
        pred = pred.dropna(subset=["pred_label"])
        pred["pred_label"] = pred["pred_label"].round().astype(int)

    pred = pred.drop_duplicates(subset=["subject_id"], keep="first")
    label = label.drop_duplicates(subset=["subject_id"], keep="first")

    merged = pred.merge(label[["subject_id", "label"]], on="subject_id", how="inner")
    if merged.empty:
        raise ValueError("no overlapping subjects between prediction csv and label csv")

    y_true = merged["label"].to_numpy(dtype=np.int64)
    y_pred = merged["pred_label"].to_numpy(dtype=np.int64)
    metrics = binary_metrics(y_true, y_pred)

    if "pred_prob" in merged.columns:
        merged["pred_prob"] = pd.to_numeric(merged["pred_prob"], errors="coerce")
        valid_prob = merged.dropna(subset=["pred_prob"])
        if not valid_prob.empty:
            metrics["auc"] = auc_rank(
                valid_prob["label"].to_numpy(dtype=np.int64),
                valid_prob["pred_prob"].to_numpy(dtype=np.float64),
            )

    metrics["n_eval_subjects"] = int(len(merged))
    metrics["n_pred_subjects"] = int(len(pred))
    metrics["n_label_subjects"] = int(len(label))

    print(json.dumps(metrics, indent=2))
    if args.output_json is not None:
        args.output_json.parent.mkdir(parents=True, exist_ok=True)
        args.output_json.write_text(json.dumps(metrics, indent=2), encoding="utf-8")
        print(f"Saved metrics JSON: {args.output_json}")


if __name__ == "__main__":
    main()
