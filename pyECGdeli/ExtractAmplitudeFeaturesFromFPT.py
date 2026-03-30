import numpy as np

def ExtractAmplitudeFeaturesFromFPT(FPT, signal):
    """
    Extract amplitude features from FPT annotations and signal.
    
    Parameters:
    - FPT: list of FPT arrays, one per lead. Each FPT[i] is shape (num_beats, 13)
    - signal: 2D numpy array of shape (num_leads, num_samples)
           MATLAB uses (num_samples, num_leads) but after transpose becomes (num_leads, num_samples)
    
    Returns:
    - feature_12leads: numpy array of shape (num_leads, num_beats, 5 features)
      Features order: P wave, Q peak, R peak, S peak, T wave amplitudes
    """
    # MATLAB: FPT_mat = cat(3,FPT{:})
    # This concatenates cell arrays along 3rd dimension: (num_beats, 13, num_leads)
    if isinstance(FPT, list):
        FPT_mat = np.stack(FPT, axis=2)  # (num_beats, 13, num_leads)
    else:
        FPT_mat = FPT.copy()
    
    # MATLAB: signal is (num_samples, num_leads), so size(signal,1) is num_samples
    # Python: signal is (num_leads, num_samples), so signal.shape[1] is num_samples
    num_samples = signal.shape[1]
    num_leads = signal.shape[0]
    num_beats = FPT_mat.shape[0]
    
    # Fix annotations: MATLAB uses 1-based indexing
    # Correct values > num_samples to num_samples, and values <= 0 to 1
    FPT_mat[FPT_mat > num_samples] = num_samples
    FPT_mat[FPT_mat <= 0] = 1
    # Convert to 0-based indexing for Python
    FPT_mat = FPT_mat.astype(int) - 1
    
    feature_12leads = np.zeros((num_leads, num_beats, 5))
    
    # Extract features lead by lead
    # MATLAB: signal(FPT_mat(:,2,leadID),leadID) - signal[rows, col]
    # Python: signal[leadID, FPT_mat[:, col, leadID]] - signal[row, cols]
    for leadID in range(num_leads):
        feature_12leads[leadID, :, 0] = signal[leadID, FPT_mat[:, 1, leadID]]   # P wave amplitude (MATLAB col 2)
        feature_12leads[leadID, :, 1] = signal[leadID, FPT_mat[:, 4, leadID]]   # Q peak amplitude (MATLAB col 5)
        feature_12leads[leadID, :, 2] = signal[leadID, FPT_mat[:, 5, leadID]]   # R peak amplitude (MATLAB col 6)
        feature_12leads[leadID, :, 3] = signal[leadID, FPT_mat[:, 6, leadID]]   # S peak amplitude (MATLAB col 7)
        feature_12leads[leadID, :, 4] = signal[leadID, FPT_mat[:, 10, leadID]]  # T wave amplitude (MATLAB col 11)
        
    return feature_12leads
