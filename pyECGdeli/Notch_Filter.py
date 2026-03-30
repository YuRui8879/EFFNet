import numpy as np
import cv2
from scipy.fft import fft, ifft

def Notch_Filter(signal, samplerate, f0, width):
    """
    Python implementation of MATLAB Notch_Filter function
    
    Parameters:
        signal: 2D numpy array (samples x channels) - input signal
        samplerate: float - sampling rate in Hz
        f0: float - fundamental frequency to notch out (Hz)
        width: float - width of the notch (Hz)
        
    Returns:
        filtered_signal: 2D numpy array - notch-filtered signal
    """
    
    signal = signal.T

    # Calculate maximum harmonic number within Nyquist frequency
    K = int(np.floor(samplerate/2 * 1/f0))
    
    # Extend signal to avoid boundary effects
    extpoints = int(round(0.5 * np.ceil(samplerate/width)))
    signal_extended = np.zeros((signal.shape[0] + 2*extpoints, signal.shape[1]))
    
    for i in range(signal.shape[1]):
        # Mirror extension (similar to MATLAB's 'sp0')
        left_ext = np.flip(signal[:extpoints, i])
        right_ext = np.flip(signal[-extpoints:, i])
        signal_extended[:, i] = np.concatenate([left_ext, signal[:, i], right_ext])
    
    L = signal_extended.shape[0]  # Length of extended signal
    f = np.arange(L)/L * samplerate  # Frequency vector
    
    # Create Gaussian notch filter
    sigmaf = width
    sigma = int(np.ceil(L * sigmaf/samplerate))
    lg = 2 * round(4*sigma) + 1  # Size of Gaussian window
    lb = (lg-1)//2  # Half window size
    
    # Create Gaussian bell
    g = cv2.getGaussianKernel(lg, sigma).flatten()
    g = 1/(np.max(g)-np.min(g)) * (np.max(g)-g)  # Scale to [0,1]
    
    H = np.ones((signal_extended.shape[0], 1))  # Initialize filter
    
    # Create notches at each harmonic frequency
    for k in range(1, K+1):
        target_freq = k * f0
        b = np.argmin(np.abs(f - target_freq))  # Find closest frequency bin
        
        # Apply Gaussian notch at positive frequency
        start = max(0, b-lb)
        end = min(L, b+lb+1)
        H[start:end, :] = g[lb-(b-start):lb+(end-b)][:, np.newaxis]
        
        # Apply symmetric notch at negative frequency
        sym_b = L - b
        start = max(0, sym_b-lb)
        end = min(L, sym_b+lb+1)
        H[start:end, :] = g[lb-(sym_b-start):lb+(end-sym_b)][:, np.newaxis]
    
    # Apply filter to all channels
    H = np.tile(H, (1, signal_extended.shape[1]))
    
    # Frequency domain filtering
    X = fft(signal_extended, axis=0)
    Y = H * X
    filtered_signal = np.real(ifft(Y, axis=0))
    
    # Remove extension
    return filtered_signal[extpoints:-extpoints, :].T
