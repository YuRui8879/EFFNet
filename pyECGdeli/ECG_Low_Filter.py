import numpy as np
from scipy.signal import butter, zpk2sos, sosfiltfilt
import cv2
from scipy.ndimage import uniform_filter1d
from Isoline_Correction import Isoline_Correction
# Inputs:
#       signal: ecg signal to be filtered. In the multichannel case every column
#           of the signal matrix should be a channel.
#       samplerate: sample frequency in Hz of the signal 
#       lowpass_frequency: cutoff frequency of the lowpass filter 
#       varargin: type of filter 'butterworth', 'gauss', 'smooth'

# Outputs:
#       filtered_signal: filtered ecg signal.
# Example Usage:
#       [filteredsignal]=ECG_Low_Filter(signal,250,150)

def ECG_Low_Filter(signal, samplerate, lowpass_frequency, varargin='butterworth'):

    NCH = signal.shape[0]
    l = int(round(samplerate * 10))

    extended_signal = np.zeros((NCH, signal.shape[1] + 2*l))
    
    for i in range(NCH):
        # Right extension (mirroring)
        right_ext = np.pad(signal[i, :], (0, l), mode='reflect')
        
        # Left extension (mirroring)
        full_ext = np.pad(right_ext, (l, 0), mode='reflect')
        
        extended_signal[i, :] = full_ext

    if lowpass_frequency > samplerate / 2:
        raise ValueError("Lowpass frequency must be lower than half the sample rate.")
    
    if varargin == 'smooth':
        nw = int(round(samplerate / lowpass_frequency))
        for i in range(NCH):
            extended_signal[i, :] = uniform_filter1d(extended_signal[i, :], size=nw, mode='nearest')
    
    elif varargin == 'guass':
        sigmaf = lowpass_frequency
        sigma = samplerate / (2 * np.pi * sigmaf)
        length_gauss = 2 * round(4 * sigma) + 1
        
        # Create 1D Gaussian kernel
        h = cv2.getGaussianKernel(length_gauss, sigma)
        
        for i in range(NCH):
            extended_signal[i, :] = np.convolve(extended_signal[i, :], h.flatten(), mode='same')

    elif varargin == 'butterworth':
        order = 3
        z, p, k = butter(order, 2*lowpass_frequency/samplerate, btype='low', output='zpk')
        sos = zpk2sos(z, p, k)
        
        for j in range(NCH):
            extended_signal[i, :] = sosfiltfilt(sos, extended_signal[i, :])

    else:
        raise ValueError('Invalid argument')
    
    extended_signal = extended_signal[:, l:-l]  # Remove extensions
    extended_signal, _, _, _ = Isoline_Correction(extended_signal)

    return extended_signal
