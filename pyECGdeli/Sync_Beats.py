import numpy as np
from Check_Small_RR import Check_Small_RR
from Check_Position_ECG_Waves import Check_Position_ECG_Waves

def Sync_Beats(FPT_Cell, samplerate):

    print('Syncing beats...')

    N_Channels = len(FPT_Cell)

    if N_Channels == 1:
        print('Only one channel present in structure. No synchronization of channels needed.')
        return FPT_Cell[0], FPT_Cell

    M = np.empty((0, 13))
    FPT_Cell_Synced = [np.empty((0, 13)) for _ in range(N_Channels)]

    Time_Limit = 100  # ms
    Voting_Threshold = 0.5

    for n in range(N_Channels):

        size_n = FPT_Cell[n].shape[0]
        comp_mat = np.zeros((size_n, N_Channels), dtype=int)
        pos_mat = np.zeros_like(comp_mat)

        # hapeomp_matloat
        samp_point_Pon_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_Ppeak_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_Poff_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_QRSon_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_R_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_Q_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_S_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_QRSoff_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_J_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_Ton_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_Tpeak_mat = np.zeros_like(comp_mat, dtype=float)
        samp_point_Toff_mat = np.zeros_like(comp_mat, dtype=float)

        for i in range(size_n):

            for j in range(N_Channels):
                if FPT_Cell[j].size == 0:
                    continue
                diffs = np.abs(FPT_Cell[n][i, 5] - FPT_Cell[j][:, 5]) * 1000 / samplerate
                pos = np.argmin(diffs)
                Timedif = diffs[pos]

                if Timedif <= Time_Limit:
                    comp_mat[i, j] = 1
                    pos_mat[i, j] = pos
                    samp_point_Pon_mat[i, j] = FPT_Cell[j][pos, 0]
                    samp_point_Ppeak_mat[i, j] = FPT_Cell[j][pos, 1]
                    samp_point_Poff_mat[i, j] = FPT_Cell[j][pos, 2]
                    samp_point_QRSon_mat[i, j] = FPT_Cell[j][pos, 3]
                    samp_point_Q_mat[i, j] = FPT_Cell[j][pos, 4]
                    samp_point_R_mat[i, j] = FPT_Cell[j][pos, 5]
                    samp_point_S_mat[i, j] = FPT_Cell[j][pos, 6]
                    samp_point_QRSoff_mat[i, j] = FPT_Cell[j][pos, 7]
                    samp_point_J_mat[i, j] = FPT_Cell[j][pos, 8]
                    samp_point_Ton_mat[i, j] = FPT_Cell[j][pos, 9]
                    samp_point_Tpeak_mat[i, j] = FPT_Cell[j][pos, 10]
                    samp_point_Toff_mat[i, j] = FPT_Cell[j][pos, 11]

            V = comp_mat[i, :].sum() / N_Channels
            if V >= Voting_Threshold:
                PonPOS = round(np.median(samp_point_Pon_mat[i, comp_mat[i, :] == 1]))
                PpeakPOS = round(np.median(samp_point_Ppeak_mat[i, comp_mat[i, :] == 1]))
                PoffPOS = round(np.median(samp_point_Poff_mat[i, comp_mat[i, :] == 1]))
                QRSonPOS = round(np.median(samp_point_QRSon_mat[i, comp_mat[i, :] == 1]))
                RPOS = round(np.median(samp_point_R_mat[i, comp_mat[i, :] == 1]))
                QPOS = round(np.median(samp_point_Q_mat[i, comp_mat[i, :] == 1]))
                SPOS = round(np.median(samp_point_S_mat[i, comp_mat[i, :] == 1]))
                QRSoffPOS = round(np.median(samp_point_QRSoff_mat[i, comp_mat[i, :] == 1]))
                JPOS = round(np.median(samp_point_J_mat[i, comp_mat[i, :] == 1]))
                TonPOS = round(np.median(samp_point_Ton_mat[i, comp_mat[i, :] == 1]))
                TpeakPOS = round(np.median(samp_point_Tpeak_mat[i, comp_mat[i, :] == 1]))
                ToffPOS = round(np.median(samp_point_Toff_mat[i, comp_mat[i, :] == 1]))

                new_row = np.array([PonPOS, PpeakPOS, PoffPOS, QRSonPOS, QPOS, RPOS, SPOS, 
                                QRSoffPOS, JPOS, TonPOS, TpeakPOS, ToffPOS, 0])
                M = np.vstack([M, new_row])

                for l in range(N_Channels):
                    if comp_mat[i, l]:
                        row_to_add = np.append(FPT_Cell[l][int(pos_mat[i, l]), :12], 0)
                        FPT_Cell_Synced[l] = np.vstack([FPT_Cell_Synced[l], row_to_add])
                    else:
                        FPT_Cell_Synced[l] = np.vstack([FPT_Cell_Synced[l], new_row])

        #  - MATLAB: FPT_Cell{j}(pos_mat(pos_mat(:,j)>0,j),:)=[]
        for j in range(N_Channels):
            indices_to_remove = pos_mat[pos_mat[:, j] > 0, j].astype(int)
            if len(indices_to_remove) > 0:
                mask = np.ones(FPT_Cell[j].shape[0], dtype=bool)
                mask[indices_to_remove] = False
                FPT_Cell[j] = FPT_Cell[j][mask, :]

    if M.shape[0] == 0:
        print('Warning: Too little QRS complexes were detected. Returning an empty FPT table')
        return np.array([]), [np.array([]) for _ in range(N_Channels)]

    ind = np.argsort(M[:, 5])
    FPT_Synced = M[ind, :]

    for i in range(N_Channels):
        FPT_Cell_Synced[i] = FPT_Cell_Synced[i][ind, :]

    _, unique_indices = np.unique(FPT_Synced[:, 5], return_index=True)
    FPT_Synced = FPT_Synced[unique_indices, :]

    for i in range(N_Channels):
        FPT_Cell_Synced[i] = FPT_Cell_Synced[i][unique_indices, :]

    # Check_Small_RR
    FPT_Synced, removed_index = Check_Small_RR(FPT_Synced, samplerate)
    for i in range(N_Channels):
        mask = np.ones(FPT_Cell_Synced[i].shape[0], dtype=bool)
        mask[removed_index] = False
        FPT_Cell_Synced[i] = FPT_Cell_Synced[i][mask, :]

    # Check_Position_ECG_Waves
    FPT_Synced, remove = Check_Position_ECG_Waves(FPT_Synced)
    for i in range(N_Channels):
        mask = np.ones(FPT_Cell_Synced[i].shape[0], dtype=bool)
        mask[remove] = False
        FPT_Cell_Synced[i] = FPT_Cell_Synced[i][mask, :]

    if FPT_Synced.shape[0] < 3:
        print('Warning: Too little QRS complexes were detected. Returning an empty FPT table')
        FPT_Synced = np.array([])
        FPT_Cell_Synced = [np.array([]) for _ in range(N_Channels)]

    print('Done')
    return FPT_Synced, FPT_Cell_Synced

