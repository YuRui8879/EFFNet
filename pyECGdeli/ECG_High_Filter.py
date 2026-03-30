import numpy as np
import cv2
from Isoline_Correction import Isoline_Correction
from scipy.signal import butter, zpk2sos, sosfiltfilt

# Inputs:
#       signal: ecg signal to be filtered. In the multichannel case every column
#           of the signal matrix should be a channel.
#       samplerate: sample frequency in Hz of the signal 
#       highpass_frequency: cutoff frequency of the highpass filter 
#       varargin: type of filter 'butterworth', 'gauss', 'smooth'
# Outputs:
#       filtered_signal: filtered ecg signal.
# Example Usage:
#       [filteredsignal]=ECG_High_Filter(signal,250,0.5)

def ECG_High_Filter(signal,samplerate,highpass_frequency,varargin = 'butterworth'):

    NCH = signal.shape[0]
    l = int(round(samplerate * 10))

    extended_signal = np.zeros((NCH, signal.shape[1] + 2*l))
    
    for i in range(NCH):
        # Right extension (mirroring)
        right_ext = np.pad(signal[i, :], (0, l), mode='reflect')
        
        # Left extension (mirroring)
        full_ext = np.pad(right_ext, (l, 0), mode='reflect')
        
        extended_signal[i, :] = full_ext
    
    if highpass_frequency > samplerate / 2:
        raise ValueError("Highpass frequency must be lower than half the sample rate.")
    
    if varargin == 'butterworth' or varargin == 'smooth':
        order = 3
        z, p, k = butter(order, 2*highpass_frequency/samplerate, btype='high', output='zpk')
        sos = zpk2sos(z, p, k)
        
        # Apply filter to each channel
        for j in range(NCH):
            extended_signal[j, :] = sosfiltfilt(sos, extended_signal[j, :])
        
    elif varargin == 'gauss':
        # Gaussian highpass filter
        sigmaf = highpass_frequency
        sigma = samplerate / (2 * np.pi * sigmaf)
        length_gauss = 2 * round(4 * sigma) + 1
        
        # Create Gaussian kernel (similar to fspecial in MATLAB)
        h = cv2.getGaussianKernel(length_gauss, sigma)
        h = -h  # Invert Gaussian
        h[len(h)//2] += 1  # Center tap adjustment
        
        # Apply filter to each channel
        for i in range(NCH):
            extended_signal[i, :] = np.convolve(extended_signal[i, :], h.flatten(), mode='same')

    else:
        raise ValueError("Unknown filter type. Use 'butterworth', 'gauss', or 'smooth'.")
    
    extended_signal = extended_signal[:, l:-l]  # Remove extensions
    extended_signal, _, _, _ = Isoline_Correction(extended_signal)

    return extended_signal
