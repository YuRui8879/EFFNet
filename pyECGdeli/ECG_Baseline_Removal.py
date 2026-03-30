import numpy as np
from scipy.interpolate import pchip_interpolate
from Isoline_Correction import Isoline_Correction

# Inputs:      
#       signal: Single or multichannel ECG signal. The channel must be a column vector.
#       samplerate: Sample frequency of the ECG signal
#       window_length: Window length to obtain the local medians. The length must
#           be given in seconds.
#       overlap: Percentual overlap between neighboring windows. The overlap must
#           be number between 0 and 1. If set to 1 the windows will be centered at
#           every sample value of the given signal.
# Outputs:
#       filtered_signal: The filtered signal after baseline removal
#       baseline: Baseline estimation calculated using the mentioned algorithm.
# Example Usage:
#       [filtered_signal,baseline]=ECG_Baseline_Removal(signal,250,1,0.5)

def ECG_Baseline_Removal(signal, samplerate, window_length, overlap):

    NCH = int(signal.shape[0])
    L = int(signal.shape[1])

    baseline = np.zeros((NCH, L))
    filtered_signal = np.zeros((NCH, L))

    window_length = int(round(window_length * samplerate))
    window_length = window_length + 1 - (window_length % 2)
    window_half_length = (window_length - 1) // 2

    if overlap >= 0 and overlap < 1:
        N = int(np.floor((L - window_length * overlap) / (window_length * (1 - overlap))))
        center = np.round(window_length * (1 - overlap) * np.arange(N)).astype(int) + window_half_length + 1
    elif overlap == 1:
        center = np.arange(L).reshape(-1, 1) + 1
        N = len(center)
    else:
        raise ValueError("Overlap must be between 0 and 1.")
    
    for j in range(NCH):
        baseline_points = np.zeros(len(center))
        for i in range(N):
            leftInt = max(center[i] - window_half_length - 1, 0)
            rightInt = min(center[i] + window_half_length, L)
            baseline_points[i] = np.median(signal[j, leftInt:rightInt])
        
        baseline[j, :] = pchip_interpolate(center.flatten(), baseline_points, np.arange(1, L+1))
        filtered_signal[j, :] = signal[j, :] - baseline[j, :]

        filtered_signal_channel = filtered_signal[j, :].copy().reshape(1, -1)
        filtered_signal_channel, offset, _, _ = Isoline_Correction(filtered_signal_channel)
        filtered_signal[j, :] = filtered_signal_channel.flatten()
        baseline[j, :] = baseline[j, :] + offset

    return filtered_signal, baseline
