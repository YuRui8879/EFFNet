import numpy as np
from ECG_Baseline_Removal import ECG_Baseline_Removal

def Remove_PQRS(signal, samplerate, FPT):
    """
    Remove PQRS complexes from ECG signal using baseline compensation and sigmoid approximation.

    Parameters:
        signal: 1D numpy array, ECG signal
        samplerate: float, sampling rate in Hz
        FPT: 2D numpy array, fiducial points table (beats x features)

    Returns:
        replaced_signal: 1D numpy array, signal with PQRS removed
        intervalSigmoid: 2D numpy array, intervals where removal was applied (start, end)
    """

    # Baseline removal (assuming you have implemented ECG_Baseline_Removal)
    w = 0.75  # 750 ms window
    _, baseline = ECG_Baseline_Removal(signal[np.newaxis, :], samplerate, w, 0.75)
    w = 2  # 2 seconds window
    _, baseline = ECG_Baseline_Removal(baseline, samplerate, w, 0.75)
    signal = signal - baseline

    replaced_signal = signal.squeeze().copy()
    signal = signal.squeeze()
    intervalSigmoid = np.full((FPT.shape[0], 2), np.nan)

    for i in range(FPT.shape[0]):
        # Estimate width of normal QRS complex
        if i == 0:
            Remove_L = int(round((1/3) * FPT[i, 5]))  # MATLAB idx 6 -> Python idx 5
        else:
            Remove_L = int(round((1/3) * (FPT[i, 5] - FPT[i-1, 5])))

        if FPT[i, 6] == 0:  # MATLAB idx 7 -> Python idx 6
            Remove_R = int(round(0.08 * samplerate))  # 80 ms
        else:
            Remove_R = int(round(FPT[i, 6] - FPT[i, 5] + 0.05 * samplerate))

        n1 = int(np.ceil(samplerate * 0.01))  # 10 ms window
        n2 = int(np.ceil(samplerate * 0.01))  # 10 ms window

        xc = np.linspace(-6, 6, Remove_L + Remove_R + 1)
        c = 1.0 / (1.0 + np.exp(-xc))  # sigmoid function

        start_idx = int(FPT[i, 5] - Remove_L)
        end_idx = int(FPT[i, 5] + Remove_R)

        if start_idx < 0:
            PQRS = replaced_signal[:end_idx+1]
            y1 = np.mean(PQRS[:n1])
            y2 = np.mean(PQRS[-n2:])
            replaced_signal[:end_idx+1] = (y2 - y1) * c[-len(PQRS):] + y1
            intervalSigmoid[i, 0] = 0
            intervalSigmoid[i, 1] = end_idx
        elif end_idx >= len(signal):
            PQRS = replaced_signal[start_idx:]
            y1 = np.mean(PQRS[:n1])
            y2 = np.mean(PQRS[-n2:])
            replaced_signal[start_idx:] = (y2 - y1) * c[:len(PQRS)] + y1
            intervalSigmoid[i, 0] = start_idx
            intervalSigmoid[i, 1] = len(replaced_signal) - 1
        else:
            PQRS = replaced_signal[start_idx:end_idx+1]
            y1 = np.mean(PQRS[:n1])
            y2 = np.mean(PQRS[-n2:])
            replaced_signal[start_idx:end_idx+1] = (y2 - y1) * c + y1
            intervalSigmoid[i, 0] = start_idx
            intervalSigmoid[i, 1] = end_idx

    return replaced_signal, intervalSigmoid
