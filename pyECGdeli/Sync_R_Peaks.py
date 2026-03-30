import numpy as np
from Check_Small_RR import Check_Small_RR

def Sync_R_Peaks(FPT_Cell, samplerate):
    N_Channels = len(FPT_Cell)
    if N_Channels == 1:
        print('Only one channel present in structure. No synchronization of channels needed.')
        return FPT_Cell[0], FPT_Cell

    M = np.empty((0, FPT_Cell[0].shape[1]))
    FPT_Cell_Synced = [np.empty((0, FPT_Cell[0].shape[1])) for _ in range(N_Channels)]

    Time_Limit = 100  # ms
    Voting_Threshold = 0.5

    for n in range(N_Channels):
        comp_mat = np.zeros((FPT_Cell[n].shape[0], N_Channels), dtype=int)
        pos_mat = np.zeros_like(comp_mat)
        samp_point_R_mat = np.zeros_like(comp_mat, dtype=float)

        for i in range(FPT_Cell[n].shape[0]):
            for j in range(N_Channels):
                if FPT_Cell[j].size == 0:
                    continue
                diffs = np.abs(FPT_Cell[n][i, 5] - FPT_Cell[j][:, 5]) * 1000 / samplerate  # time diff in ms
                Timedif = np.min(diffs)
                pos = np.argmin(diffs)
                if Timedif <= Time_Limit:
                    comp_mat[i, j] = 1
                    pos_mat[i, j] = pos
                    samp_point_R_mat[i, j] = FPT_Cell[j][pos, 5]

            V = np.sum(comp_mat[i, :]) / N_Channels
            if V >= Voting_Threshold:
                accepted_indices = comp_mat[i, :] == 1
                median_RPOS = np.median(samp_point_R_mat[i, accepted_indices])
                RPOS = int(round(median_RPOS))

                # Create new fiducial points row: zeros(1,5), RPOS, zeros(1,7)
                new_row = np.zeros(FPT_Cell[0].shape[1])
                new_row[5] = RPOS

                M = np.vstack([M, new_row])

                for l in range(N_Channels):
                    if comp_mat[i, l]:
                        accepted_row = np.zeros(FPT_Cell[0].shape[1])
                        accepted_row[5] = FPT_Cell[l][pos_mat[i, l], 5]
                        FPT_Cell_Synced[l] = np.vstack([FPT_Cell_Synced[l], accepted_row])
                    else:
                        FPT_Cell_Synced[l] = np.vstack([FPT_Cell_Synced[l], new_row])

        # Remove accepted beats from all channels
        for j in range(N_Channels):
            accepted_positions = pos_mat[:, j][pos_mat[:, j] > 0].astype(int)
            if accepted_positions.size > 0:
                mask = np.ones(FPT_Cell[j].shape[0], dtype=bool)
                mask[accepted_positions] = False
                FPT_Cell[j] = FPT_Cell[j][mask]

    # Sort M by R peak position (6th column index 5)
    sort_idx = np.argsort(M[:, 5])
    FPT_Synced = M[sort_idx, :]
    for i in range(N_Channels):
        FPT_Cell_Synced[i] = FPT_Cell_Synced[i][sort_idx, :]

    # Remove duplicates
    _, unique_idx = np.unique(FPT_Synced[:, 5], return_index=True)
    FPT_Synced = FPT_Synced[unique_idx, :]
    for i in range(N_Channels):
        FPT_Cell_Synced[i] = FPT_Cell_Synced[i][unique_idx, :]

    # Remove small RR intervals (<250ms)
    FPT_Synced, removed_index = Check_Small_RR(FPT_Synced, samplerate)
    for i in range(N_Channels):
        if removed_index.size > 0:
            mask = np.ones(FPT_Cell_Synced[i].shape[0], dtype=bool)
            mask[removed_index] = False
            FPT_Cell_Synced[i] = FPT_Cell_Synced[i][mask]

    return FPT_Synced, FPT_Cell_Synced



