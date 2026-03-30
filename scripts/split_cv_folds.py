#!/usr/bin/env python3
"""
Randomly split subject_id list into K folds for cross-validation.

Input:
- label.csv (must contain column: subject_id)

Output:
- fold{i}_subject_idlist.txt (i starts from 1), one subject_id per line
"""

from __future__ import annotations

import argparse
import csv
import random
from pathlib import Path
from typing import List, Tuple


def load_unique_subject_ids(label_path: Path) -> Tuple[List[str], int]:
    subject_ids: List[str] = []
    seen = set()
    duplicate_count = 0

    with label_path.open("r", encoding="utf-8-sig", newline="") as f:
        reader = csv.DictReader(f)
        if reader.fieldnames is None or "subject_id" not in reader.fieldnames:
            raise ValueError(f"{label_path} must contain column 'subject_id'.")

        for row in reader:
            sid = (row.get("subject_id") or "").strip()
            if not sid:
                continue
            if sid in seen:
                duplicate_count += 1
                continue
            seen.add(sid)
            subject_ids.append(sid)

    if not subject_ids:
        raise ValueError(f"No valid subject_id found in: {label_path}")

    return subject_ids, duplicate_count


def split_folds(subject_ids: List[str], n_folds: int, seed: int) -> List[List[str]]:
    shuffled = list(subject_ids)
    rng = random.Random(seed)
    rng.shuffle(shuffled)

    folds: List[List[str]] = [[] for _ in range(n_folds)]
    for i, sid in enumerate(shuffled):
        folds[i % n_folds].append(sid)
    return folds


def write_folds(folds: List[List[str]], output_dir: Path) -> None:
    output_dir.mkdir(parents=True, exist_ok=True)
    for i, fold_ids in enumerate(folds, start=1):
        out_file = output_dir / f"fold{i}_subject_idlist.txt"
        with out_file.open("w", encoding="utf-8", newline="\n") as f:
            if fold_ids:
                f.write("\n".join(fold_ids) + "\n")
        print(f"Saved: {out_file} (n={len(fold_ids)})")


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Randomly split label.csv subject_id into K folds and save subject_id list per fold."
    )
    parser.add_argument(
        "--label_path",
        type=Path,
        required=True,
        help="Path to label.csv (must include subject_id column).",
    )
    parser.add_argument(
        "--output_dir",
        type=Path,
        default=Path("cv_folds"),
        help="Output directory for fold subject_id list files. Default: cv_folds",
    )
    parser.add_argument(
        "--n_folds",
        type=int,
        default=5,
        help="Number of folds. Default: 5",
    )
    parser.add_argument(
        "--seed",
        type=int,
        default=42,
        help="Random seed for reproducible split. Default: 42",
    )
    args = parser.parse_args()

    if not args.label_path.exists() or not args.label_path.is_file():
        raise ValueError(f"Invalid --label_path: {args.label_path}")
    if args.n_folds < 2:
        raise ValueError("--n_folds must be >= 2.")

    subject_ids, duplicate_count = load_unique_subject_ids(args.label_path)
    folds = split_folds(subject_ids, args.n_folds, args.seed)
    write_folds(folds, args.output_dir)

    print(
        f"Done. total_subjects={len(subject_ids)}, "
        f"duplicates_ignored={duplicate_count}, folds={args.n_folds}, seed={args.seed}"
    )


if __name__ == "__main__":
    main()
