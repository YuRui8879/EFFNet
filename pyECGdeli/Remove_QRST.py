import numpy as np

def Remove_QRST(signal, samplerate, FPT):
    """
    Function replaces known QRS-T parts with a sigmoidal function.
    perc (=percentage of an RR interval) says how much of the RR-interval is overwritten.
    
    Parameters:
    signal: 1D numpy array, ECG signal
    samplerate: sampling frequency in Hz
    FPT: numpy array with feature points, assumed shape (N, M), where column 6 is R peak
    
    Returns:
    sig_killed: signal after QRS-T removal
    perc: percentage of RR interval overwritten
    """
    # Calculate sizes based on median RR interval
    median_RR = np.median(np.diff(FPT[:,5]))  # MATLAB index 6 -> python 5
    L1 = int(min(1/3*median_RR, 0.5*samplerate))
    L2 = int(min(2/3*median_RR, 1.0*samplerate))
    L = L1 + L2 + 1

    # Poincare plot analysis to exclude beats with rhythm deviation
    RR = np.diff(FPT[:,5])
    X = np.column_stack((RR[:-1], RR[1:]))
    index = np.arange(X.shape[0])

    for _ in range(2):
        meanX = np.mean(X[index], axis=0)
        SCORE = (X - meanX) @ ((1/np.sqrt(2)) * np.array([[1, -1],[1,1]]))
        D1 = np.abs(SCORE[:,0])
        D2 = np.abs(SCORE[:,1])
        Thl1 = 2.5*np.std(D1)
        Thl2 = 0.7*np.std(D2)
        index = np.where((D1 < Thl1) & (D2 < Thl2))[0]
        if index.size == 0:
            break
    
    Preselected_Beats_Index = index + 1  # MATLAB indexing
    
    # If too few beats selected, apply relaxed criteria
    if len(Preselected_Beats_Index) < (1/3)*FPT.shape[0]:
        if len(index) == 0:
            index = np.where((SCORE[:,0]>=-Thl1) & (SCORE[:,1]<=Thl2))[0]
        else:
            index = np.where((SCORE[:,0]>=np.min(SCORE[index,0])) & (SCORE[:,1]<=np.max(SCORE[index,1])))[0]
        Preselected_Beats_Index = index + 1
        L1 = int(min(1/3*median_RR, 0.5*samplerate))
        L2 = int(min(2/3*np.median(X[index,1]), 1.0*samplerate))
        L = L1 + L2 + 1

    TemplateLength = L
    posRpeak = L1 + 1
    perc = (TemplateLength - posRpeak - 0.05*samplerate) / TemplateLength

    sig_killed = np.copy(signal)
    rpeak = FPT[:,5]  # R peak indices
    r_before = np.roll(rpeak, 1)
    RRint = rpeak[1:] - r_before[1:]

    # Replace QRS-T parts by sigmoidal transition
    for i in range(len(rpeak)-1):
        Remove_L = int(round(FPT[i,5] - FPT[i,4] + 30e-3 * samplerate))
        Remove_R = int(round(RRint[i] * perc))

        if FPT[i,5] - Remove_L <= 0:
            xc = np.linspace(-6, 6, int(FPT[i,5]) + Remove_R)
            c = 1 / (1 + np.exp(-xc))
            y1 = signal[0]
            y2 = signal[int(FPT[i,5]) + Remove_R]
            sig_killed[:int(FPT[i,5]) + Remove_R] = (y2 - y1) * c + y1
        elif FPT[i+1,5] + Remove_R >= len(signal):
            xc = np.linspace(-6, 6, len(signal) - (int(FPT[i,5]) - Remove_L) + 1)
            c = 1 / (1 + np.exp(-xc))
            y1 = signal[int(FPT[i,5]) - Remove_L - 1]
            y2 = signal[-1]
            sig_killed[int(FPT[i,5]) - Remove_L - 1:] = (y2 - y1) * c + y1
        else:
            xc = np.linspace(-6, 6, 1 + Remove_R + Remove_L)
            c = 1 / (1 + np.exp(-xc))
            y1 = signal[int(FPT[i,5]) - Remove_L - 1]
            y2 = signal[int(FPT[i,5]) + Remove_R + 1]
            sig_killed[int(FPT[i,5]) - Remove_L:int(FPT[i,5]) + Remove_R + 1] = (y2 - y1) * c + y1

    return sig_killed, perc
