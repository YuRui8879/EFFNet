#!/usr/bin/env python3
"""
Extract median ECG waveform from CardioSoft XML and save as .med.

Output .med is compatible with dbtools.loadmedian:
- int16 binary
- interleaved by sample (N x 12)
- loadmedian will reshape as (-1, 12).T

Signal values are converted to uV using XML Resolution (uV per LSB).
"""

from __future__ import annotations

import argparse
import re
import struct
import xml.etree.ElementTree as ET
from pathlib import Path
from typing import Dict, List, Sequence, Tuple


CANONICAL_LEADS = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]


def parse_ints(text: str) -> List[int]:
    return [int(x) for x in re.findall(r"-?\d+", text or "")]


def parse_float(text: str | None, default: float) -> float:
    if text is None:
        return default
    text = text.strip()
    if not text:
        return default
    return float(text)


def parse_lead_order(text: str | None) -> List[str]:
    if text is None:
        return []
    return [x.strip() for x in text.split(",") if x.strip()]


def pick_lead_order(lead_to_values: Dict[str, List[int]], xml_lead_order: Sequence[str]) -> List[str]:
    # Prefer canonical order when all 12 leads exist, matching dbtools conventions.
    if all(ld in lead_to_values for ld in CANONICAL_LEADS):
        return list(CANONICAL_LEADS)

    ordered = [ld for ld in xml_lead_order if ld in lead_to_values]
    if ordered:
        return ordered
    return list(lead_to_values.keys())


def load_median_samples(root: ET.Element) -> Tuple[List[List[int]], List[str], float, float]:
    median = root.find(".//RestingECGMeasurements/MedianSamples")
    if median is None:
        median = root.find(".//MedianSamples")
    if median is None:
        raise ValueError("Missing <MedianSamples> in XML.")

    fs = parse_float(median.findtext("SampleRate"), 500.0)
    resolution_uv_per_lsb = parse_float(median.findtext("Resolution"), 1.0)

    measurement_lead_order = parse_lead_order(
        root.findtext(".//RestingECGMeasurements/MeasurementTable/LeadOrder")
    )

    wave_nodes = median.findall("WaveformData")
    if not wave_nodes:
        raise ValueError("No <WaveformData> under <MedianSamples>.")

    lead_to_values: Dict[str, List[int]] = {}
    for i, node in enumerate(wave_nodes):
        lead = node.attrib.get("lead", f"ch{i + 1}")
        values = parse_ints(node.text or "")
        if not values:
            raise ValueError(f"Empty waveform for lead: {lead}")
        lead_to_values[lead] = values

    lead_order = pick_lead_order(lead_to_values, measurement_lead_order)
    if len(lead_order) != 12:
        raise ValueError(
            f"dbtools.loadmedian expects 12 leads, but got {len(lead_order)} leads: {lead_order}"
        )

    lengths = [len(lead_to_values[ld]) for ld in lead_order]
    if len(set(lengths)) != 1:
        raise ValueError(f"Inconsistent lead lengths in MedianSamples: {lengths}")
    n_samples = lengths[0]

    data_uv: List[List[int]] = []
    for i in range(n_samples):
        row_uv = []
        for ld in lead_order:
            uv = int(round(lead_to_values[ld][i] * resolution_uv_per_lsb))
            if uv < -32768 or uv > 32767:
                raise ValueError(f"Value {uv} (uV) is out of int16 range.")
            row_uv.append(uv)
        data_uv.append(row_uv)

    return data_uv, lead_order, fs, resolution_uv_per_lsb


def write_med(path: Path, data_uv: Sequence[Sequence[int]]) -> Path:
    if not data_uv:
        raise ValueError("No data to write.")

    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("wb") as f:
        for row in data_uv:
            f.write(struct.pack("<" + ("h" * len(row)), *row))
    return path


def write_info(path: Path, source_xml: Path, leads: Sequence[str], fs: float, resolution: float, n_samples: int) -> None:
    with path.open("w", encoding="utf-8", newline="\n") as f:
        f.write(f"source_xml: {source_xml}\n")
        f.write("format: int16 interleaved (N x 12), compatible with dbtools.loadmedian\n")
        f.write("unit: uV\n")
        f.write(f"fs_hz: {fs:g}\n")
        f.write(f"resolution_uv_per_lsb: {resolution:g}\n")
        f.write(f"n_samples: {n_samples}\n")
        f.write(f"lead_order: {','.join(leads)}\n")


def process_one_xml(xml_path: Path, output_dir: Path, write_info_flag: bool) -> Path:
    root = ET.parse(xml_path).getroot()
    data_uv, leads, fs, resolution = load_median_samples(root)

    record_name = xml_path.stem
    med_path = output_dir / f"{record_name}.med"
    write_med(med_path, data_uv)

    if write_info_flag:
        info_path = output_dir / f"{record_name}.txt"
        write_info(info_path, xml_path, leads, fs, resolution, len(data_uv))
        print(f"Saved: {info_path}")

    print(f"Saved: {med_path}")
    print(
        f"Summary: samples={len(data_uv)}, leads={len(leads)}, fs={fs:g} Hz, unit=uV"
    )
    return med_path


def main() -> None:
    parser = argparse.ArgumentParser(
        description="Batch extract median ECG from XML directory and save .med files compatible with dbtools.loadmedian."
    )
    parser.add_argument(
        "--xml_path",
        type=Path,
        required=True,
        help="Directory containing XML files.",
    )
    parser.add_argument(
        "--output-dir",
        type=Path,
        default=Path("median_out"),
        help="Output folder. Default: median_out",
    )
    parser.add_argument(
        "--write-info",
        action="store_true",
        help="Also write a .txt metadata file beside .med.",
    )
    parser.add_argument(
        "--recursive",
        action="store_true",
        help="Recursively scan XML files in subdirectories.",
    )
    args = parser.parse_args()

    if not args.xml_path.exists() or not args.xml_path.is_dir():
        raise ValueError(f"Input path is not a directory: {args.xml_path}")

    if args.recursive:
        xml_files = sorted(args.xml_path.rglob("*.xml"))
    else:
        xml_files = sorted(args.xml_path.glob("*.xml"))

    if not xml_files:
        raise ValueError(f"No XML files found in directory: {args.xml_path}")

    args.output_dir.mkdir(parents=True, exist_ok=True)

    ok = 0
    failed = 0
    for xml_path in xml_files:
        try:
            med_path = process_one_xml(
                xml_path=xml_path,
                output_dir=args.output_dir,
                write_info_flag=args.write_info,
            )
            print(f"dbtools usage: loadmedian('{med_path.with_suffix('').as_posix()}')")
            ok += 1
        except Exception as exc:
            failed += 1
            print(f"Failed: {xml_path} -> {exc}")

    print(f"Done. total={len(xml_files)}, success={ok}, failed={failed}")


if __name__ == "__main__":
    main()
