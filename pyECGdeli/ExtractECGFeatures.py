import numpy as np
import pandas as pd


def calculate_ecg_axis(amplitudes):
    """
    Calculate ECG axis angle (degrees) using Lead I and aVF.

    Parameters
    ----------
    amplitudes : np.ndarray
        Shape (12,) for one wave across 12 leads.

    Returns
    -------
    float
        Axis angle in degrees.
    """
    lead_i = amplitudes[0]
    lead_avf = amplitudes[5]

    if lead_i == 0 and lead_avf == 0:
        return 0

    return np.arctan2(lead_avf, lead_i) * 180 / np.pi


def ExtractECGFeatures(
    Amplitude_feature_12leads,
    Timing_feature_12leads,
    Timing_feature_sync,
    FPT_Cell,
    sig,
    amplitude_scale_to_uv=1000.0,
):
    """
    Extract complete ECG feature set.

    Parameters
    ----------
    Amplitude_feature_12leads : np.ndarray
        Shape (12, n_beats, 5), ordered as [P, Q, R, S, T].
    Timing_feature_12leads : np.ndarray
        Shape (12, n_beats, 7).
    Timing_feature_sync : np.ndarray
        Shape (n_beats, 8).
    FPT_Cell : list
        List of FPT arrays for each lead.
    sig : np.ndarray
        ECG signal, shape (12, n_samples).
    amplitude_scale_to_uv : float
        Scale factor to convert input amplitudes to uV:
        - 1000.0 if input is mV
        - 1.0 if input is already uV

    Returns
    -------
    dict
        ECG feature dictionary.
    """
    n_beats = Amplitude_feature_12leads.shape[1]
    lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    features = {}

    # Global timing features
    features["nBeats"] = n_beats
    features["VentricularRate"] = 60000.0 / np.median(Timing_feature_sync[:, 7])
    features["PQInterval"] = np.median(Timing_feature_sync[:, 3])
    features["PDuration"] = np.median(Timing_feature_sync[:, 0])
    features["QRSDuration"] = np.median(Timing_feature_sync[:, 1])
    features["QTInterval"] = np.median(Timing_feature_sync[:, 5])
    features["QTCInterval"] = np.median(Timing_feature_sync[:, 6])

    # Axis features
    p_median = np.median(Amplitude_feature_12leads[:, :, 0], axis=1)
    r_median = np.median(Amplitude_feature_12leads[:, :, 2], axis=1)
    t_median = np.median(Amplitude_feature_12leads[:, :, 4], axis=1)

    features["PAxis"] = calculate_ecg_axis(p_median)
    features["RAxis"] = calculate_ecg_axis(r_median)
    features["TAxis"] = calculate_ecg_axis(t_median)

    # Amplitude features (uV)
    for i, lead in enumerate(lead_names):
        features[f"PAmplitude_{lead}"] = np.median(Amplitude_feature_12leads[i, :, 0]) * amplitude_scale_to_uv
        features[f"QAmplitude_{lead}"] = np.median(Amplitude_feature_12leads[i, :, 1]) * amplitude_scale_to_uv
        features[f"RAmplitude_{lead}"] = np.median(Amplitude_feature_12leads[i, :, 2]) * amplitude_scale_to_uv
        features[f"SAmplitude_{lead}"] = np.median(Amplitude_feature_12leads[i, :, 3]) * amplitude_scale_to_uv
        features[f"TAmplitude_{lead}"] = np.median(Amplitude_feature_12leads[i, :, 4]) * amplitude_scale_to_uv

    # Split-wave amplitudes are disabled by requirement.
    for lead in lead_names:
        features[f"P1Amplitude_{lead}"] = 0
        features[f"R1Amplitude_{lead}"] = 0
        features[f"S1Amplitude_{lead}"] = 0
        features[f"T1Amplitude_{lead}"] = 0

    # Duration features
    for i, lead in enumerate(lead_names):
        if i < len(FPT_Cell) and FPT_Cell[i] is not None and len(FPT_Cell[i]) > 0:
            fpt = FPT_Cell[i]
            q_durations = []
            r_durations = []
            s_durations = []

            for beat_idx in range(len(fpt)):
                if not np.isnan(fpt[beat_idx, 3]) and not np.isnan(fpt[beat_idx, 4]):
                    q_durations.append(2 * (fpt[beat_idx, 4] - fpt[beat_idx, 3]))

                if not np.isnan(fpt[beat_idx, 4]) and not np.isnan(fpt[beat_idx, 5]):
                    r_durations.append(2 * (fpt[beat_idx, 5] - fpt[beat_idx, 4]))

                if not np.isnan(fpt[beat_idx, 5]) and not np.isnan(fpt[beat_idx, 6]):
                    s_durations.append(2 * (fpt[beat_idx, 6] - fpt[beat_idx, 5]))

            features[f"QDuration_{lead}"] = np.median(q_durations) if q_durations else 0
            features[f"RDuration_{lead}"] = np.median(r_durations) if r_durations else 0
            features[f"SDuration_{lead}"] = np.median(s_durations) if s_durations else 0

            # Split-wave duration is disabled by requirement.
            features[f"R1Duration_{lead}"] = 0
        else:
            features[f"QDuration_{lead}"] = 0
            features[f"RDuration_{lead}"] = 0
            features[f"SDuration_{lead}"] = 0
            features[f"R1Duration_{lead}"] = 0

    # J, JX, JXE amplitude features
    avg_rr_samples = np.median(Timing_feature_sync[:, 7]) / 2

    for i, lead in enumerate(lead_names):
        if i < len(FPT_Cell) and FPT_Cell[i] is not None and len(FPT_Cell[i]) > 0:
            fpt = FPT_Cell[i]
            j_amplitudes = []
            jx_amplitudes = []
            jxe_amplitudes = []

            for beat_idx in range(len(fpt)):
                if not np.isnan(fpt[beat_idx, 7]):
                    j_pos = int(fpt[beat_idx, 7])
                    if 0 <= j_pos < sig.shape[1]:
                        j_amplitudes.append(sig[i, j_pos])

                        jx_pos = int(j_pos + avg_rr_samples / 16)
                        if 0 <= jx_pos < sig.shape[1]:
                            jx_amplitudes.append(sig[i, jx_pos])

                        jxe_pos = int(j_pos + avg_rr_samples / 8)
                        if 0 <= jxe_pos < sig.shape[1]:
                            jxe_amplitudes.append(sig[i, jxe_pos])

            features[f"JAmplitude_{lead}"] = np.median(j_amplitudes) * amplitude_scale_to_uv if j_amplitudes else 0
            features[f"JXAmplitude_{lead}"] = np.median(jx_amplitudes) * amplitude_scale_to_uv if jx_amplitudes else 0
            features[f"JXEAmplitude_{lead}"] = np.median(jxe_amplitudes) * amplitude_scale_to_uv if jxe_amplitudes else 0
        else:
            features[f"JAmplitude_{lead}"] = 0
            features[f"JXAmplitude_{lead}"] = 0
            features[f"JXEAmplitude_{lead}"] = 0

    return features


def save_features_to_csv(features, filename="ecg_features.csv"):
    """
    Save ECG features to a CSV file.

    Parameters
    ----------
    features : dict
        Feature dictionary.
    filename : str
        Output CSV filename.
    """
    df = pd.DataFrame([features])
    df.to_csv(filename, index=False)
    print(f"Features saved to {filename}")


def print_all_features(features):
    """
    Print all ECG features.

    Parameters
    ----------
    features : dict
        Feature dictionary.
    """
    print("\n" + "=" * 80)
    print("COMPLETE ECG FEATURE EXTRACTION RESULTS")
    print("=" * 80)

    print("\n--- Global Features ---")
    print(f"{'nBeats':<25} {features['nBeats']}")
    print(f"{'VentricularRate (bpm)':<25} {features['VentricularRate']:.2f}")
    print(f"{'PQInterval (ms)':<25} {features['PQInterval']:.2f}")
    print(f"{'PDuration (ms)':<25} {features['PDuration']:.2f}")
    print(f"{'QRSDuration (ms)':<25} {features['QRSDuration']:.2f}")
    print(f"{'QTInterval (ms)':<25} {features['QTInterval']:.2f}")
    print(f"{'QTCInterval (ms)':<25} {features['QTCInterval']:.2f}")
    print(f"{'PAxis (degrees)':<25} {features['PAxis']:.2f}")
    print(f"{'RAxis (degrees)':<25} {features['RAxis']:.2f}")
    print(f"{'TAxis (degrees)':<25} {features['TAxis']:.2f}")

    lead_names = ["I", "II", "III", "aVR", "aVL", "aVF", "V1", "V2", "V3", "V4", "V5", "V6"]

    print("\n--- Amplitude Features by Lead (uV) ---")
    print(
        f"{'Lead':<6} {'P':>8} {'P1':>8} {'Q':>8} {'R':>8} {'S':>8} {'R1':>8} {'S1':>8} "
        f"{'J':>8} {'JX':>8} {'JXE':>8} {'T':>8} {'T1':>8}"
    )
    print("-" * 120)

    for lead in lead_names:
        print(
            f"{lead:<6} "
            f"{features[f'PAmplitude_{lead}']:>8.1f} "
            f"{features[f'P1Amplitude_{lead}']:>8.1f} "
            f"{features[f'QAmplitude_{lead}']:>8.1f} "
            f"{features[f'RAmplitude_{lead}']:>8.1f} "
            f"{features[f'SAmplitude_{lead}']:>8.1f} "
            f"{features[f'R1Amplitude_{lead}']:>8.1f} "
            f"{features[f'S1Amplitude_{lead}']:>8.1f} "
            f"{features[f'JAmplitude_{lead}']:>8.1f} "
            f"{features[f'JXAmplitude_{lead}']:>8.1f} "
            f"{features[f'JXEAmplitude_{lead}']:>8.1f} "
            f"{features[f'TAmplitude_{lead}']:>8.1f} "
            f"{features[f'T1Amplitude_{lead}']:>8.1f}"
        )

    print("\n--- Duration Features by Lead (ms) ---")
    print(f"{'Lead':<6} {'Q':>8} {'R':>8} {'S':>8} {'R1':>8}")
    print("-" * 40)

    for lead in lead_names:
        print(
            f"{lead:<6} "
            f"{features[f'QDuration_{lead}']:>8.1f} "
            f"{features[f'RDuration_{lead}']:>8.1f} "
            f"{features[f'SDuration_{lead}']:>8.1f} "
            f"{features[f'R1Duration_{lead}']:>8.1f}"
        )

    print("\n" + "=" * 80)
