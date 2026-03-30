import numpy as np

# Inputs:
#       signal: multi or single channel ECG. Every channel of the signal must be a
#           column of this matrix
#       varagin: optional input used to give the number of bins used to create the
#           histogram for the estimation of the mode. The default value is 2^10=1024
# Outputs:
#       filteredsignal: multi or single channel filtered signal for wich the 
#           offset has been compensated in every channel. The isoline of each ECG 
#           should be now around zero
#       offset: vector or scalar containing the estimated offset (most frequent
#           amplitude) of the each channel in the ECG signal
#       frequency_matrix: the columns of this matrix contain the frequencies used 
#           for the histogram of each ECG channel  
#       bin_matrix: the columns of this matrix contain the amplitudes used for
#           the histogram of each ECG channel
# Example Usage:
#       [filteredsignal,offset,frequency_matrix,bins_matrix]=Isoline_Correction(signal)

def Isoline_Correction(signal, number_bins=None):
    filteredsignal = np.zeros(signal.shape)
    number_channels = signal.shape[0]

    if number_bins is None:
        number_bins = min(2**10, signal.shape[1])

    frequency_matrix = np.zeros((number_bins, number_channels))
    bins_matrix = np.zeros_like(frequency_matrix)
    offset = np.zeros(number_channels)

    for i in range(number_channels):
        hist, bin_edges = np.histogram(signal[i, :], bins=number_bins)
        bin_centers = (bin_edges[:-1] + bin_edges[1:]) / 2

        frequency_matrix[:, i] = hist
        bins_matrix[:, i] = bin_centers 

        # Find the mode (most frequent value)
        mode_index = np.argmax(hist)
        offset[i] = bin_edges[mode_index]

        # Subtract the offset from the signal
        filteredsignal[i, :] = signal[i, :] - offset[i]


    return filteredsignal, offset, frequency_matrix, bins_matrix
