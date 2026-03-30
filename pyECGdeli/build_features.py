import argparse
from pathlib import Path
from pprint import pformat
import xml.etree.ElementTree as ET

import numpy as np

from ECG_Baseline_Removal import ECG_Baseline_Removal
from ECG_High_Filter import ECG_High_Filter
from ECG_Low_Filter import ECG_Low_Filter
from Notch_Filter import Notch_Filter
from Isoline_Correction import Isoline_Correction
from Annotate_ECG_Multi import Annotate_ECG_Multi
from ExtractAmplitudeFeaturesFromFPT import ExtractAmplitudeFeaturesFromFPT
from ExtractIntervalFeaturesFromFPT import ExtractIntervalFeaturesFromFPT
from ExtractECGFeatures import ExtractECGFeatures

feature_keys = ['VentricularRate', 'PQInterval', 'PDuration', 'QRSDuration', 
'QTInterval', 'QTCInterval', 'PAxis', 'RAxis', 'TAxis', 
'nBeats', 'PAmplitude_I', 'PAmplitude_II', 
'PAmplitude_III', 'PAmplitude_aVR', 'PAmplitude_aVL', 
'PAmplitude_aVF', 'PAmplitude_V1', 'PAmplitude_V2', 'PAmplitude_V3', 
'PAmplitude_V4', 'PAmplitude_V5', 'PAmplitude_V6', 'P1Amplitude_I', 
'P1Amplitude_II', 'P1Amplitude_III', 'P1Amplitude_aVR', 'P1Amplitude_aVL', 
'P1Amplitude_aVF', 'P1Amplitude_V1', 'P1Amplitude_V2', 'P1Amplitude_V3', 
'P1Amplitude_V4', 'P1Amplitude_V5', 'P1Amplitude_V6', 'QAmplitude_I', 
'QAmplitude_II', 'QAmplitude_III', 'QAmplitude_aVR', 'QAmplitude_aVL', 
'QAmplitude_aVF', 'QAmplitude_V1', 'QAmplitude_V2', 'QAmplitude_V3', 
'QAmplitude_V4', 'QAmplitude_V5', 'QAmplitude_V6', 'QDuration_I', 
'QDuration_II', 'QDuration_III', 'QDuration_aVR', 'QDuration_aVL',
'QDuration_aVF', 'QDuration_V1', 'QDuration_V2', 'QDuration_V3',
'QDuration_V4', 'QDuration_V5', 'QDuration_V6', 'RAmplitude_I',
'RAmplitude_II', 'RAmplitude_III', 'RAmplitude_aVR', 'RAmplitude_aVL', 
'RAmplitude_aVF', 'RAmplitude_V1', 'RAmplitude_V2', 'RAmplitude_V3', 
'RAmplitude_V4', 'RAmplitude_V5', 'RAmplitude_V6', 'RDuration_I', 
'RDuration_II', 'RDuration_III', 'RDuration_aVR', 'RDuration_aVL', 
'RDuration_aVF', 'RDuration_V1', 'RDuration_V2', 'RDuration_V3', 
'RDuration_V4', 'RDuration_V5', 'RDuration_V6', 'SAmplitude_I', 
'SAmplitude_II', 'SAmplitude_III', 'SAmplitude_aVR', 'SAmplitude_aVL', 
'SAmplitude_aVF', 'SAmplitude_V1', 'SAmplitude_V2', 'SAmplitude_V3',
'SAmplitude_V4', 'SAmplitude_V5', 'SAmplitude_V6', 'SDuration_I', 
'SDuration_II', 'SDuration_III', 'SDuration_aVR', 'SDuration_aVL', 
'SDuration_aVF', 'SDuration_V1', 'SDuration_V2', 'SDuration_V3',
'SDuration_V4', 'SDuration_V5', 'SDuration_V6', 'R1Amplitude_I', 
'R1Amplitude_II', 'R1Amplitude_III', 'R1Amplitude_aVR', 
'R1Amplitude_aVL', 'R1Amplitude_aVF', 'R1Amplitude_V1', 
'R1Amplitude_V2', 'R1Amplitude_V3', 'R1Amplitude_V4', 'R1Amplitude_V5',
'R1Amplitude_V6', 'R1Duration_I', 'R1Duration_II', 'R1Duration_III', 
'R1Duration_aVR', 'R1Duration_aVL', 'R1Duration_aVF', 'R1Duration_V1',
'R1Duration_V2', 'R1Duration_V3', 'R1Duration_V4', 'R1Duration_V5', 
'R1Duration_V6', 'S1Amplitude_I', 'S1Amplitude_II', 'S1Amplitude_III', 
'S1Amplitude_aVR', 'S1Amplitude_aVL', 'S1Amplitude_aVF', 'S1Amplitude_V1', 
'S1Amplitude_V2', 'S1Amplitude_V3', 'S1Amplitude_V4', 'S1Amplitude_V5', 
'S1Amplitude_V6', 'JAmplitude_I', 'JAmplitude_II', 'JAmplitude_III', 
'JAmplitude_aVR', 'JAmplitude_aVL', 'JAmplitude_aVF', 'JAmplitude_V1', 
'JAmplitude_V2', 'JAmplitude_V3', 'JAmplitude_V4', 'JAmplitude_V5', 
'JAmplitude_V6', 'JXAmplitude_I', 'JXAmplitude_II', 'JXAmplitude_III',
'JXAmplitude_aVR', 'JXAmplitude_aVL', 'JXAmplitude_aVF', 'JXAmplitude_V1', 
'JXAmplitude_V2', 'JXAmplitude_V3', 'JXAmplitude_V4', 'JXAmplitude_V5',
'JXAmplitude_V6', 'JXEAmplitude_I', 'JXEAmplitude_II', 'JXEAmplitude_III', 
'JXEAmplitude_aVR', 'JXEAmplitude_aVL', 'JXEAmplitude_aVF', 'JXEAmplitude_V1',
'JXEAmplitude_V2', 'JXEAmplitude_V3', 'JXEAmplitude_V4', 'JXEAmplitude_V5', 
'JXEAmplitude_V6', 'TAmplitude_I', 'TAmplitude_II', 'TAmplitude_III', 
'TAmplitude_aVR', 'TAmplitude_aVL', 'TAmplitude_aVF', 'TAmplitude_V1', 
'TAmplitude_V2', 'TAmplitude_V3', 'TAmplitude_V4', 'TAmplitude_V5', 
'TAmplitude_V6', 'T1Amplitude_I', 'T1Amplitude_II', 'T1Amplitude_III', 
'T1Amplitude_aVR', 'T1Amplitude_aVL', 'T1Amplitude_aVF', 'T1Amplitude_V1', 
'T1Amplitude_V2', 'T1Amplitude_V3', 'T1Amplitude_V4', 'T1Amplitude_V5', 
'T1Amplitude_V6']

def zero_payload():
    payload = {"conclusion": []}
    for key in feature_keys:
        payload[key] = 0.0
    return payload


def to_safe_number_with_flag(value):
    try:
        number = float(value)
    except Exception:
        return 0.0, False
    if not np.isfinite(number):
        return 0.0, False
    return number, True


def build_payload_and_status(raw_features, notes=None):
    payload = zero_payload()
    computed_features = []
    filled_zero_missing = []
    filled_zero_invalid = []

    for key in feature_keys:
        if key not in raw_features:
            filled_zero_missing.append(key)
            continue

        number, ok = to_safe_number_with_flag(raw_features[key])
        if ok:
            payload[key] = number
            computed_features.append(key)
        else:
            filled_zero_invalid.append(key)

    filled_zero_features = filled_zero_missing + filled_zero_invalid
    status = {
        "record_status": "ok",
        "computed_count": len(computed_features),
        "filled_zero_count": len(filled_zero_features),
        "filled_zero_missing_count": len(filled_zero_missing),
        "filled_zero_invalid_count": len(filled_zero_invalid),
        "computed_features": computed_features,
        "filled_zero_missing_features": filled_zero_missing,
        "filled_zero_invalid_features": filled_zero_invalid,
        "filled_zero_features": filled_zero_features,
    }
    if notes:
        status["notes"] = notes
    return payload, status


def parse_float(text, default):
    if text is None:
        return default
    text = str(text).strip()
    if not text:
        return default
    return float(text)


def parse_waveform_values(text):
    values = np.fromstring((text or "").strip(), sep=",", dtype=np.float64)
    if values.size == 0:
        raise RuntimeError("empty waveform data")
    return values


def load_signal_from_xml(xml_file):
    root = ET.parse(xml_file).getroot()
    strip_data = root.find("StripData")
    if strip_data is None:
        strip_data = root.find(".//StripData")
    if strip_data is None:
        raise RuntimeError("missing StripData in XML")

    fs = parse_float(strip_data.findtext("SampleRate"), 500.0)
    resolution_uv_per_lsb = parse_float(strip_data.findtext("Resolution"), 1.0)

    wave_nodes = strip_data.findall("WaveformData")
    if not wave_nodes:
        raise RuntimeError("no WaveformData found in StripData")

    lead_to_wave = {}
    for i, node in enumerate(wave_nodes):
        lead = node.attrib.get("lead", f"ch{i + 1}")
        lead_to_wave[lead] = parse_waveform_values(node.text)

    lead_order_text = strip_data.findtext("LeadOrder")
    if not lead_order_text:
        lead_order_text = root.findtext(".//RestingECGMeasurements/MeasurementTable/LeadOrder")
    if lead_order_text:
        lead_order = [
            x.strip()
            for x in lead_order_text.split(",")
            if x.strip() and x.strip() in lead_to_wave
        ]
    else:
        lead_order = list(lead_to_wave.keys())

    if not lead_order:
        raise RuntimeError("failed to determine lead order")

    lengths = [lead_to_wave[lead].shape[0] for lead in lead_order]
    n_samples = min(lengths)
    if n_samples <= 0:
        raise RuntimeError("invalid waveform length in XML")

    # shape: [n_leads, n_samples], in uV
    sig = np.vstack([lead_to_wave[lead][:n_samples] for lead in lead_order]) * resolution_uv_per_lsb
    return sig.astype(np.float64), int(round(fs))


def extract_features_from_xml(xml_file):
    sig, fs = load_signal_from_xml(xml_file)

    if fs is None or fs <= 0:
        fs = 1000

    sig = np.asarray(sig, dtype=np.float64)
    if sig.ndim != 2:
        raise RuntimeError(f"unexpected signal shape: {sig.shape}")

    # Follow test.py first 35 lines: preprocess -> annotate -> extract features.
    sig, _ = ECG_Baseline_Removal(sig, fs, 1, 0.5)
    sig = ECG_High_Filter(sig, fs, 1)
    sig = ECG_Low_Filter(sig, fs, 40)
    sig = Notch_Filter(sig, fs, 50, 1)
    sig, _, _, _ = Isoline_Correction(sig)

    annotated = Annotate_ECG_Multi(sig, fs)
    if annotated is None:
        raise RuntimeError("Annotate_ECG_Multi returned empty result")

    fpt_multi_channel, fpt_cell = annotated
    amplitude_feature_12leads = ExtractAmplitudeFeaturesFromFPT(fpt_cell, sig)
    timing_feature_12leads, timing_feature_sync = ExtractIntervalFeaturesFromFPT(
        fpt_cell, fpt_multi_channel
    )
    raw_features = ExtractECGFeatures(
        amplitude_feature_12leads,
        timing_feature_12leads,
        timing_feature_sync,
        fpt_cell,
        sig,
        amplitude_scale_to_uv=1.0,
    )
    return build_payload_and_status(raw_features)


def collect_xml_files(input_dir, recursive):
    pattern = "**/*.xml" if recursive else "*.xml"
    return sorted(input_dir.glob(pattern))


def output_txt_path(record_base, input_dir, output_dir):
    if output_dir is None:
        return record_base.with_suffix(".txt")

    try:
        relative_base = record_base.relative_to(input_dir)
    except ValueError:
        relative_base = Path(record_base.name)
    output_base = output_dir / relative_base
    output_base.parent.mkdir(parents=True, exist_ok=True)
    return output_base.with_suffix(".txt")


def main():
    parser = argparse.ArgumentParser(
        description=(
            "Read raw ECG from XML StripData, extract ECG features, "
            "and write GIR txt files readable by dbtools.loadgirtxt."
        )
    )
    parser.add_argument("--input-dir", default="data", help="Directory containing XML files.")
    parser.add_argument(
        "--output-dir",
        default=None,
        help="Output directory for txt files. Default: write next to each record.",
    )
    parser.add_argument(
        "--no-recursive",
        action="store_true",
        help="Only search top-level input directory for .xml files.",
    )
    args = parser.parse_args()

    input_dir = Path(args.input_dir).resolve()
    output_dir = Path(args.output_dir).resolve() if args.output_dir else None
    recursive = not args.no_recursive

    records = [path.resolve() for path in collect_xml_files(input_dir, recursive)]

    if not records:
        print(f"No .xml record found in: {input_dir}")
        return

    success = 0
    for xml_file in records:
        record_base = xml_file.with_suffix("")
        try:
            payload, feature_status = extract_features_from_xml(xml_file)
            success += 1
            status = "OK"
        except Exception as ex:
            payload = zero_payload()
            feature_status = {
                "computed_count": 0,
                "filled_zero_count": len(feature_keys),
            }
            status = f"FAILED ({ex})"

        txt_file = output_txt_path(record_base, input_dir, output_dir)
        txt_file.parent.mkdir(parents=True, exist_ok=True)
        txt_file.write_text(pformat(payload, width=120, sort_dicts=False), encoding="utf-8")
        print(
            f"[{status}] {xml_file} -> {txt_file} | "
            f"computed={feature_status['computed_count']}, "
            f"filled_zero={feature_status['filled_zero_count']}"
        )

    print(f"Done. Success: {success}/{len(records)}")


if __name__ == "__main__":
    main()
