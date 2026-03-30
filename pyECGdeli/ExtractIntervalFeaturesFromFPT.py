import numpy as np

def ExtractIntervalFeaturesFromFPT(FPT, FPT_MultiChannel):
    """
    Extract interval/timing features from FPT annotations.
    
    Parameters:
    - FPT: list of FPT arrays, one per lead. Each FPT[i] is shape (num_beats, 13)
    - FPT_MultiChannel: synchronized FPT array of shape (num_beats, 13)
    
    Returns:
    - features_leadwise: array of shape (num_leads, num_beats, 7)
    - features_sync: array of shape (num_beats, 8)
    """
    # MATLAB: FPT_mat = cat(3,FPT{:}) - concatenate along 3rd dimension
    if isinstance(FPT, list):
        if len(FPT) == 0:
            return np.zeros((0, 0, 7)), np.zeros((0, 8))
        FPT_mat = np.stack(FPT, axis=2)  # (num_beats, 13, num_leads)
    else:
        FPT_mat = np.array(FPT)
        
    num_leads = FPT_mat.shape[2]
    num_beats = FPT_mat.shape[0]

    if num_beats == 0:
        return np.zeros((num_leads, 0, 7)), np.zeros((0, 8))

    # Initialize features_leadwise matrix: num_leads x num_beats x 7
    features_leadwise = np.zeros((num_leads, num_beats, 7))

    # MATLAB: squeeze(FPT_mat(:,3,:)-FPT_mat(:,1,:))' 
    # squeeze removes singleton dimensions, then transpose
    # Result: (num_leads, num_beats)
    features_leadwise[:, :, 0] = 2 * (FPT_mat[:, 2, :] - FPT_mat[:, 0, :]).T  # P wave duration (col 3-1)
    features_leadwise[:, :, 1] = 2 * (FPT_mat[:, 7, :] - FPT_mat[:, 3, :]).T  # QRS duration (col 8-4)
    features_leadwise[:, :, 2] = 2 * (FPT_mat[:, 11, :] - FPT_mat[:, 9, :]).T # T wave duration (col 12-10)
    features_leadwise[:, :, 3] = 2 * (FPT_mat[:, 3, :] - FPT_mat[:, 0, :]).T  # PQ interval (col 4-1)
    features_leadwise[:, :, 4] = 2 * (FPT_mat[:, 5, :] - FPT_mat[:, 0, :]).T  # PR interval (col 6-1)
    features_leadwise[:, :, 5] = 2 * (FPT_mat[:, 11, :] - FPT_mat[:, 3, :]).T # QT interval (col 12-4)

    # RR interval: MATLAB: 2.*squeeze(diff(FPT_mat(:,6,:)))'
    # diff along axis 0 (beats), then transpose
    rr = 2 * np.diff(FPT_mat[:, 5, :], axis=0).T  # (num_leads, num_beats-1)
    if rr.shape[1] == 0:
        rr = np.zeros((num_leads, num_beats))
    else:
        # Duplicate last RR value: rr(:,end+1) = rr(:,end)
        rr = np.hstack([rr, rr[:, -1:]])  # (num_leads, num_beats)
    features_leadwise[:, :, 6] = rr

    # Synchronized features
    # Replace values < 5 with NaN
    FPT_mat_sync = FPT_mat.copy().astype(float)
    FPT_mat_sync[FPT_mat_sync < 5] = np.nan

    features_sync = np.zeros((num_beats, 8))

    # MATLAB maxk(A, k, dim) returns k largest elements along dimension dim
    # MATLAB mink(A, k, dim) returns k smallest elements along dimension dim
    # For k=2 along dim=2 (across leads), we want 2nd largest and 2nd smallest
    
    def get_kth_largest(arr, k=2):
        """Get k-th largest value along axis 1, ignoring NaNs"""
        # Sort in descending order along axis 1
        sorted_arr = -np.sort(-arr, axis=1)  # negative sort for descending
        return sorted_arr[:, k-1]  # k-1 because 0-indexed
    
    def get_kth_smallest(arr, k=2):
        """Get k-th smallest value along axis 1, ignoring NaNs"""
        sorted_arr = np.sort(arr, axis=1)
        return sorted_arr[:, k-1]

    # Calculate synchronized timing features
    # MATLAB: maxk(squeeze(FPT_mat(:,3,:)),2,2) returns shape (num_beats, 2)
    # We want the 2nd column, which is the 2nd largest value
    pwd = 2 * (get_kth_largest(FPT_mat_sync[:, 2, :]) - get_kth_smallest(FPT_mat_sync[:, 0, :]))
    features_sync[:, 0] = pwd  # P wave duration

    qrsd = 2 * (get_kth_largest(FPT_mat_sync[:, 7, :]) - get_kth_smallest(FPT_mat_sync[:, 3, :]))
    features_sync[:, 1] = qrsd  # QRS duration

    tdur = 2 * (get_kth_largest(FPT_mat_sync[:, 11, :]) - get_kth_smallest(FPT_mat_sync[:, 9, :]))
    features_sync[:, 2] = tdur  # T wave duration

    pqi = 2 * (get_kth_largest(FPT_mat_sync[:, 3, :]) - get_kth_smallest(FPT_mat_sync[:, 0, :]))
    features_sync[:, 3] = pqi  # PQ interval

    pri = 2 * (get_kth_largest(FPT_mat_sync[:, 5, :]) - get_kth_smallest(FPT_mat_sync[:, 0, :]))
    features_sync[:, 4] = pri  # PR interval

    qti = 2 * (get_kth_largest(FPT_mat_sync[:, 11, :]) - get_kth_smallest(FPT_mat_sync[:, 3, :]))
    features_sync[:, 5] = qti  # QT interval

    # RR interval for multi-channel
    # MATLAB: 2.*squeeze(diff(FPT_MultiChannel(:,6)))
    # Column 6 in MATLAB = index 5 in Python
    if num_beats <= 1:
        rr_multi = np.zeros(num_beats)
    else:
        rr_multi = 2 * np.diff(FPT_MultiChannel[:, 5])
        rr_multi = np.append(rr_multi, rr_multi[-1])  # rr_multi(end+1,1) = rr_multi(end,1)
    features_sync[:, 7] = rr_multi  # RR interval

    # QTc Framingham correction
    # MATLAB: 1000.*(features_sync(:,6)./1000+0.154.*(1-0.001.*rr_multi))
    features_sync[:, 6] = 1000 * (features_sync[:, 5] / 1000 + 0.154 * (1 - 0.001 * rr_multi))

    return features_leadwise, features_sync
