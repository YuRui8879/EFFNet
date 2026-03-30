import numpy as np

def Check_Small_RR(FPT, samplerate):
    """
    FPT: numpy array shape (N, M), 6th column (index 5) contains R peak positions (samples)
    samplerate: sampling rate in Hz
    Returns:
    - FPT_Checked: FPT after removing beats with RR interval <= 250 ms
    - removed_index: indices of removed beats in the original FPT
    """

    FPT_Checked = FPT.copy()
    remove = []

    RR = np.abs(np.diff(FPT_Checked[:, 5])) / samplerate * 1000
    RR250pos = np.where(RR <= 250)[0]

    while RR250pos.size > 0:
        for i in RR250pos:
            if 2 <= i <= FPT_Checked.shape[0] - 4:
                Rloc = FPT_Checked[np.array([i-2, i-1, i, i+1, i+2, i+3]), 5]
                RR1 = np.diff(np.concatenate([Rloc[0:2], Rloc[3:6]]))
                RR2 = np.diff(np.concatenate([Rloc[0:3], Rloc[4:6]]))
                d1 = np.sum(np.abs(np.diff(RR1)))
                d2 = np.sum(np.abs(np.diff(RR2)))
                if d1 > d2:
                    remove.append(i)
                else:
                    remove.append(i + 1)
            elif i < 2:
                remove.append(i + 1)
            elif i > FPT_Checked.shape[0] - 4:
                remove.append(i)

        remove = sorted(set(remove))

        mask = np.ones(FPT_Checked.shape[0], dtype=bool)
        mask[remove] = False
        FPT_Checked = FPT_Checked[mask]

        # RR
        remove = []
        RR = np.abs(np.diff(FPT_Checked[:, 5])) / samplerate * 1000
        RR250pos = np.where(RR <= 250)[0]

    removed_index = np.where(~np.isin(FPT[:, 5], FPT_Checked[:, 5]))[0]

    return FPT_Checked, removed_index

