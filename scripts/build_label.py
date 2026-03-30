#!/usr/bin/env python3
"""
Build median_label_class2.csv for records that already have .med files.

Required info files under info_csv_dir:
- 31.csv     (gender: 0=female, 1=male)
- 12144.csv  (height, cm)
- 21002.csv  (weight, kg)
- 24105.csv  (LVM)

For each info file, only the first data column after eid is used.
Label rule:
- female (0): label = 1 if LVM/BSA > 55 else 0
- male   (1): label = 1 if LVM/BSA > 72 else 0
BSA (Du Bois): 0.007184 * height^0.725 * weight^0.425
"""

from __future__ import annotations

import argparse
import csv
import re
from pathlib import Path
from typing import Dict, List, Optional, Tuple


def load_first_value_by_eid(csv_path: Path) -> Dict[str, str]:
    data: Dict[str, str] = {}
    with csv_path.open("r", encoding="utf-8", newline="") as f:
        reader = csv.reader(f)
        header = next(reader, None)
        if header is None or len(header) < 2:
            raise ValueError(f"{csv_path} must have at least 2 columns: eid + value")

        for row in reader:
            if not row:
                continue
            eid = row[0].strip()
            if not eid:
                continue
            value = row[1].strip() if len(row) > 1 else ""
            data[eid] = value
    return data


def parse_float_or_none(s: str) -> Optional[float]:
    s = s.strip()
    if not s:
        return None
    try:
        return float(s)
    except ValueError:
        return None


def parse_gender_or_none(s: str) -> Optional[int]:
    v = parse_float_or_none(s)
    if v is None:
        return None
    g = int(round(v))
    if g not in (0, 1):
        return None
    return g


def bsa_dubois(height_cm: float, weight_kg: float) -> float:
    return 0.007184 * (height_cm ** 0.725) * (weight_kg ** 0.425)


def get_eid_from_subject_id(subject_id: str) -> str:
    # Matching key only uses eid; suffix like "_20205_2_0" is ignored.
    # Supported examples:
    # - "1000183_20205_2_0" -> "1000183"
    # - "ukbiobank:1000183_20205_2_0" -> "1000183"
    s = subject_id.strip()
    if ":" in s:
        s = s.split(":", 1)[1]

    m = re.match(r"^(\d+)_20205_\d+_\d+$", s)
    if m:
        return m.group(1)

    m = re.match(r"^(\d+)_", s)
    if m:
        return m.group(1)

    m = re.search(r"\d+", s)
    if m:
        return m.group(0)

    return s


def collect_subject_ids_from_med(median_dir: Path) -> List[str]:
    return sorted([p.stem for p in median_dir.glob("*.med")])


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Build label CSV by matching info_csv with median_out."
    )
    parser.add_argument(
        "--info_path",
        type=Path,
        required=True,
        help="Directory containing info CSV files.",
    )
    parser.add_argument(
        "--median_path",
        type=Path,
        required=True,
        help="Directory containing .med files.",
    )
    parser.add_argument(
        "--output-csv",
        type=Path,
        default=Path("median_label_class2.csv"),
        help="Output CSV path. Default: median_label_class2.csv",
    )
    args = parser.parse_args()

    if not args.info_path.exists() or not args.info_path.is_dir():
        raise ValueError(f"Invalid info_path: {args.info_path}")
    if not args.median_path.exists() or not args.median_path.is_dir():
        raise ValueError(f"Invalid median_path: {args.median_path}")

    p_gender = args.info_path / "31.csv"
    p_height = args.info_path / "12144.csv"
    p_weight = args.info_path / "21002.csv"
    p_lvm = args.info_path / "24105.csv"
    for p in (p_gender, p_height, p_weight, p_lvm):
        if not p.exists():
            raise FileNotFoundError(f"Missing required file: {p}")

    gender_by_eid = load_first_value_by_eid(p_gender)
    height_by_eid = load_first_value_by_eid(p_height)
    weight_by_eid = load_first_value_by_eid(p_weight)
    lvm_by_eid = load_first_value_by_eid(p_lvm)

    subject_ids = collect_subject_ids_from_med(args.median_path)
    if not subject_ids:
        raise ValueError(f"No .med files found in: {args.median_path}")

    rows: List[Tuple[str, int, int]] = []
    skipped_missing = 0
    skipped_invalid = 0

    for subject_id in subject_ids:
        eid = get_eid_from_subject_id(subject_id)

        g = parse_gender_or_none(gender_by_eid.get(eid, ""))
        h = parse_float_or_none(height_by_eid.get(eid, ""))
        w = parse_float_or_none(weight_by_eid.get(eid, ""))
        lvm = parse_float_or_none(lvm_by_eid.get(eid, ""))

        if g is None or h is None or w is None or lvm is None:
            skipped_missing += 1
            continue
        if h <= 0 or w <= 0:
            skipped_invalid += 1
            continue

        bsa = bsa_dubois(h, w)
        if bsa <= 0:
            skipped_invalid += 1
            continue

        lvm_bsa = lvm / bsa
        if g == 0:
            label = 1 if lvm_bsa > 55.0 else 0
        else:
            label = 1 if lvm_bsa > 72.0 else 0

        rows.append((subject_id, label, g))

    args.output_csv.parent.mkdir(parents=True, exist_ok=True)
    with args.output_csv.open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["subject_id", "label", "gender"])
        for subject_id, label, g in rows:
            writer.writerow([subject_id, label, g])

    print(f"Saved: {args.output_csv}")
    print(
        "Summary: "
        f"med_files={len(subject_ids)}, written={len(rows)}, "
        f"skipped_missing={skipped_missing}, skipped_invalid={skipped_invalid}"
    )


if __name__ == "__main__":
    main()
