import numpy as np


def Check_Position_ECG_Waves(FPT):
    """
    Remove beats with invalid wave ordering in the fiducial point table.

    Parameters
    ----------
    FPT : np.ndarray
        Fiducial point table of shape (n_beats, n_features).

    Returns
    -------
    FPT_Checked : np.ndarray
        Filtered FPT with invalid beats removed.
    removed_index : np.ndarray
        Indices removed from the original FPT.
    """
    # Validate ordering using key landmarks: P peak, R peak, T peak.
    mask = np.zeros(FPT.shape[1], dtype=bool)
    mask[1] = True   # P peak
    mask[5] = True   # R peak
    mask[10] = True  # T peak

    ind_waves = (FPT.sum(axis=0) > 0) & mask

    FPT_Checked = FPT.copy()
    removed_index = []

    if ind_waves.sum() > 1:
        M = FPT[:, ind_waves]
        A = np.diff(M, axis=1)
        remove1 = ~np.all(A > 0, axis=1)

        # Keep temporal continuity between neighboring beats.
        remove2 = ~(M[:-1, -1] < M[1:, 0])
        remove2 = np.append(remove2, False)

        remove = remove1 | remove2
        FPT_Checked = FPT_Checked[~remove, :]
        removed_index = np.where(remove)[0]

    return FPT_Checked, removed_index
