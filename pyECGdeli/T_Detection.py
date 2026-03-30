import numpy as np
import pywt
from ECG_High_Filter import ECG_High_Filter
from ECG_Low_Filter import ECG_Low_Filter
from ECG_Baseline_Removal import ECG_Baseline_Removal
from Remove_PQRS import Remove_PQRS
from scipy.signal import find_peaks

def nextpow2(n):
    return int(np.ceil(np.log2(n)))

def T_Detection(signal, samplerate, FPT):
    print('Detecting T Waves...')

    signal_prefiltered=signal
    signal, intervalSigmoid = Remove_PQRS(signal,samplerate,FPT)

    signal=ECG_High_Filter(signal[np.newaxis, :],samplerate,0.3)
    signal=ECG_Low_Filter(signal,samplerate,20)

    w=750e-3
    _,baseline = ECG_Baseline_Removal(signal,samplerate,w,0.75)
    w=2
    _,baseline = ECG_Baseline_Removal(baseline,samplerate,w,0.75)
    signal = signal - baseline

    signal = signal.squeeze()

    x = max(int(np.floor(np.log2(samplerate / 2 / 7))) + 1, 1)

    n = len(signal)
    n_pow2 = nextpow2(n)

    if np.log2(n) == n_pow2:
        l = 2 ** (n_pow2 + 1)
    else:
        l = 2 ** n_pow2

    l1 = (l - n) // 2
    l2 = l - n - l1

    # MATLAB: wextend(1,'sp0',signal,l1,'r') -  l1
    ecg_w = np.pad(signal, (0, l1), mode='symmetric')
    # MATLAB: wextend(1,'sp0',ecg_w,l2,'l') -  l2  
    ecg_w = np.pad(ecg_w, (l2, 0), mode='symmetric')

    # SWT'rbio3.3'
    swd1_all = pywt.swt(ecg_w, wavelet='rbio3.3', level=x)

    ecg_w_rev = ecg_w[::-1]
    swd2_all = pywt.swt(ecg_w_rev, wavelet='rbio3.3', level=x)

    Dx1 = np.full((n, x), np.nan)
    Dx2 = np.full((n, x), np.nan)

    t = np.arange(len(ecg_w)-1, -1, -1)

    for lvl in range(x):
        #  lvl  (cD)ywt.swt  (cA, cD)
        Dx1tmp = swd1_all[lvl][1]  # 
        Dx1[:, lvl] = Dx1tmp[l2 : len(Dx1tmp) - l1]
        
        Dx2tmp = swd2_all[lvl][1]
        Dx2tmp = Dx2tmp[t]  # 
        Dx2[:, lvl] = Dx2tmp[l2 : len(Dx2tmp) - l1]

    Dx = -(Dx1 + Dx2)

    # lvl Dx
    lvl = x - 1
    abs_Dx_last_level = np.abs(Dx[:, lvl])
    pks, _ = find_peaks(abs_Dx_last_level)

    TPOS_vector = np.zeros(len(FPT), dtype=int)

    RR = np.diff(FPT[:, 5])
    next_val = np.min(RR) * 1.9

    for i in range(len(FPT)):
        if i == len(FPT) - 1 or (FPT[i + 1, 5] - FPT[i, 5]) >= next_val:
            if i == 0 or (FPT[i, 5] - FPT[i - 1, 5]) >= next_val:
                I_ext = np.where((pks > FPT[i, 7] + round(0.075 * samplerate)) & 
                                (pks < FPT[i, 7] + round(0.4 * samplerate)))[0]
            else:
                I_ext = np.where((pks > FPT[i, 7] + round(0.075 * samplerate)) & 
                                (pks < round(0.5 * (FPT[i - 1, 5] + FPT[i, 5]))))[0]
        else:
            I_ext = np.where((pks > FPT[i, 7] + round(0.075 * samplerate)) & 
                            (pks < round(0.5 * (FPT[i, 5] + FPT[i + 1, 5]))))[0]

        if len(I_ext) == 0:
            if i == len(FPT) - 1 or (FPT[i + 1, 5] - FPT[i, 5]) >= next_val:
                if i == 0 or (FPT[i, 5] - FPT[i - 1, 5]) >= next_val:
                    TPOS_vector[i] = FPT[i, 7] + round(0.075 * samplerate)
                elif i == len(FPT) - 1 and FPT[i, 5] + abs(FPT[i - 1, 5] - TPOS_vector[i - 1]) > len(signal):
                    TPOS_vector[i] = len(signal) - 3
                else:
                    TPOS_vector[i] = FPT[i, 5] + abs(FPT[i - 1, 5] - TPOS_vector[i - 1])
            else:
                TPOS_vector[i] = round(2 / 3 * FPT[i, 5] + 1 / 3 * FPT[i + 1, 5])
        else:
            indmax = I_ext[np.argmax(pks[I_ext])]
            TPOS_vector[i] = pks[indmax]

    x_iso = max(int(np.floor(np.log2(samplerate / 2 / 7))) - 1, 0)

    isoPosition = np.full((FPT.shape[0] - 1,), np.nan)
    signum = [None] * FPT.shape[0]

    for i in range(1, FPT.shape[0]):
        if FPT[i, 5] - FPT[i - 1, 5] >= next_val:
            if FPT[i, 3] - 1 * samplerate < 1:
                start_idx = int(FPT[i, 3] - round(0.5 * samplerate))
                end_idx = int(FPT[i, 3])
                signum[i] = np.sign(Dx[start_idx:end_idx, x_iso])
                sig = 1
            else:
                start_idx = int(FPT[i, 3] - round(1 * samplerate))
                end_idx = int(FPT[i, 3])
                signum[i] = np.sign(Dx[start_idx:end_idx, x_iso])
                sig = 2
            
            zerocrossings = []
            for k in range(len(signum[i]) - 1):
                if abs(signum[i][k] + signum[i][k + 1]) == 0:
                    zerocrossings.append(k)
            
            if sig == 1:
                zerocrossings = np.array(zerocrossings) + start_idx
            else:
                zerocrossings = np.array(zerocrossings) + start_idx
        else:
            start_idx = int(FPT[i - 1, 3])
            end_idx = int(FPT[i, 3])
            signum[i] = np.sign(Dx[start_idx:end_idx, x_iso])
            zerocrossings = []
            for k in range(abs(end_idx - start_idx) - 1):
                if abs(signum[i][k] + signum[i][k + 1]) == 0:
                    zerocrossings.append(k)
            zerocrossings = np.array(zerocrossings) + start_idx

        if zerocrossings.size > 0:
            diffiso = np.abs(zerocrossings - FPT[i, 3])
            min_idx = np.argmin(diffiso)
            if np.isnan(min_idx) or len(diffiso) == 0 or min_idx == 0:
                isoPosition[i - 1] = np.nan
            else:
                isoPosition[i - 1] = zerocrossings[min_idx]

    correctionIsoPos = np.where(np.isnan(isoPosition))[0]

    for isoP_idx, isoP in enumerate(correctionIsoPos):
        if isoP == 0 and isoP_idx == 0:
            isoPosition = np.delete(isoPosition, 0)
        else:
            start_idx = max(isoP - 6, 0)
            end_idx = min(isoP, len(isoPosition) - 1)
            segment = isoPosition[start_idx:end_idx]
            dIso = np.nanmean(np.diff(segment))
            isoPosition[isoP] = isoPosition[isoP - 1] + int(round(dIso))

    #  TPEAK_vector 0
    TPEAK_vector = np.zeros(TPOS_vector.shape[0], dtype=int)

    RR = np.diff(FPT[:, 5])

    X = np.column_stack((RR[:-1], RR[1:]))

    index = np.arange(X.shape[0])

    meanX1 = np.mean(X[index, 0])
    meanX2 = np.mean(X[index, 1])

    diff_X = X - np.array([meanX1, meanX2])
    SCORE = diff_X @ ((1/np.sqrt(2)) * np.array([[1, -1], [1, 1]]))

    D1 = np.abs(SCORE[:, 0])
    Thl1 = 2.5 * np.std(D1)

    index_mask = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)

    Ind_QRS_normal = np.where(index_mask)[0] + 1

    if len(Ind_QRS_normal) < 2:
        Ind_QRS_normal = np.arange(1, X.shape[0] + 1)
    else:
        Ind_QRS_normal = Ind_QRS_normal[1:-1]

    MP = np.zeros((len(Ind_QRS_normal), 2))
    SP = np.zeros_like(MP)

    for i in range(len(Ind_QRS_normal)):
        L_width = max(1, int(round(TPOS_vector[i] - FPT[i, 5] - 0.025 * samplerate)))  # MATLAB 6 -> Python 5
        
        if i == len(Ind_QRS_normal) - 1 or (FPT[i + 1, 5] - FPT[i, 5]) >= next_val:
            if i == 0 or (FPT[i, 5] - FPT[i - 1, 5]) >= next_val:
                R_width = int(round(0.2 * samplerate))
            else:
                R_width = max(1, int(round(0.5 * (FPT[i, 5] - TPOS_vector[i - 1])))
                            )
        else:
            R_width = max(1, int(round(0.5 * (FPT[i + 1, 5] - TPOS_vector[i]))))

        start_idx = TPOS_vector[i] - L_width
        end_idx = TPOS_vector[i] + R_width

        if start_idx < 0 or end_idx > len(signal):
            continue

        MP[i, 0] = np.max(Dx[start_idx:end_idx + 1, lvl])
        MP[i, 1] = np.min(Dx[start_idx:end_idx + 1, lvl])
        SP[i, 0] = np.max(signal[start_idx:end_idx + 1])
        SP[i, 1] = np.min(signal[start_idx:end_idx + 1])

    Th11 = np.quantile(MP[:, 0], 0.25)
    Th12 = np.quantile(MP[:, 0], 0.75)
    Th21 = np.quantile(MP[:, 1], 0.25)
    Th22 = np.quantile(MP[:, 1], 0.75)

    ThS11 = np.quantile(SP[:, 0], 0.25)
    ThS12 = np.quantile(SP[:, 0], 0.75)
    ThS21 = np.quantile(SP[:, 1], 0.25)
    ThS22 = np.quantile(SP[:, 1], 0.75)

    median1 = np.median(MP[(MP[:, 0] >= Th11) & (MP[:, 0] <= Th12), 0])
    median2 = np.median(MP[(MP[:, 1] >= Th21) & (MP[:, 1] <= Th22), 1])
    median3 = np.median(SP[(SP[:, 0] >= ThS11) & (SP[:, 0] <= ThS12), 0])
    median4 = np.median(SP[(SP[:, 1] >= ThS21) & (SP[:, 1] <= ThS22), 1])

    T_type = np.sign(median1 + median2 + median3 + median4)

    # Correct T_type if needed
    val_sum = median1 + median2 + median3 + median4
    if T_type == -1 and abs(val_sum) < 0.3 * Th11:
        cond1 = median1 >= abs(median2)
        cond2 = (median1 >= 0.9 * abs(median2)) and (median3 >= 0.6 * abs(median4))
        cond3 = (median1 >= 0.8 * abs(median2)) and (median3 >= 0.7 * abs(median4))
        if cond1 or cond2 or cond3:
            T_type = 1

    for i in range(len(FPT)):
        L_width = max(1, round(TPOS_vector[i] - FPT[i, 7] - 0.075 * samplerate))  # MATLAB8Python 7
        
        if i == len(FPT) - 1 or (FPT[i+1, 5] - FPT[i, 5]) >= next_val:
            if i == 0 or (FPT[i, 5] - FPT[i-1, 5]) >= next_val:
                R_width = round(0.2 * samplerate)
            else:
                R_width = max(1, round(0.5 * (FPT[i, 5] - TPOS_vector[i-1])))
        else:
            R_width = max(1, round(0.5 * (FPT[i+1, 5] - TPOS_vector[i])))

        start_idx = TPOS_vector[i] - L_width
        end_idx = TPOS_vector[i] + R_width

        if start_idx < 0 or end_idx >= len(signal):
            TPEAK_vector[i] = TPOS_vector[i]
            continue
        
        wt_lvl = Dx[start_idx:end_idx+1, lvl]
        wt_lvl_prev = Dx[start_idx:end_idx+1, lvl-1]

        I_ext_pos, _ = find_peaks(wt_lvl)
        I_ext_neg, _ = find_peaks(-wt_lvl)

        # Tigmoid
        if i < len(FPT) - 1:
            limit = None
            if (FPT[i+1, 5] - FPT[i, 5]) > next_val:
                limit = FPT[i, 5] + round(0.8 * np.min(np.diff(FPT[:, 5])))
            else:
                limit = intervalSigmoid[i+1, 0]
            I_ext_pos = I_ext_pos[I_ext_pos + start_idx <= limit]
            I_ext_neg = I_ext_neg[I_ext_neg + start_idx <= limit]

        # POS_vector
        if len(I_ext_pos) == 0 and len(I_ext_neg) == 0:
            TPEAK_vector[i] = TPOS_vector[i]
            continue

        pos_pos = np.argsort(wt_lvl[I_ext_pos])
        pos_neg = np.argsort(np.abs(wt_lvl[I_ext_neg]))

        iso = signal_prefiltered[int(isoPosition[i])] if i == 0 else signal_prefiltered[int(isoPosition[i-1])]

        normal = 1

        if T_type > 0:
            if len(pos_pos) == 1 and len(pos_neg) == 0:
                peak_idx = I_ext_pos[pos_pos[0]]
                TPEAK_vector[i] = peak_idx + start_idx
            elif len(pos_pos) == 0 and len(pos_neg) > 0:
                peak_idx = I_ext_neg[pos_neg[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 0
            elif len(pos_pos) > 1 and wt_lvl[I_ext_pos[pos_pos[-1]]] > 5 * wt_lvl[I_ext_pos[pos_pos[-2]]]:
                peak_idx = I_ext_pos[pos_pos[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
            elif (i > 0 and len(pos_pos) > 1 and 
                I_ext_pos[pos_pos[-1]] + start_idx - FPT[i, 5] > 1.4 * np.mean(TPEAK_vector[:i] - FPT[:i, 5]) and
                I_ext_pos[pos_pos[-2]] + start_idx - FPT[i, 5] < 1.4 * np.mean(TPEAK_vector[:i] - FPT[:i, 5])):
                peak_idx = I_ext_pos[pos_pos[-2]]
                TPEAK_vector[i] = peak_idx + start_idx
            elif abs(wt_lvl[I_ext_neg[pos_neg[-1]]]) > 5 * wt_lvl[I_ext_pos[pos_pos[-1]]]:
                peak_idx = I_ext_neg[pos_neg[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 0
            elif (abs(wt_lvl[I_ext_neg[pos_neg[-1]]] - iso) > 1.5 * abs(wt_lvl[I_ext_pos[pos_pos[-1]]] - iso) and
                abs(wt_lvl_prev[I_ext_neg[pos_neg[-1]]] - iso) > 5 * abs(wt_lvl_prev[I_ext_pos[pos_pos[-1]]] - iso)):
                peak_idx = I_ext_neg[pos_neg[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 0
            else:
                peak_idx = I_ext_pos[pos_pos[-1]]
                TPEAK_vector[i] = peak_idx + start_idx

            window_start = TPEAK_vector[i] - round(0.04 * samplerate)
            window_end = TPEAK_vector[i] + round(0.04 * samplerate)
            if window_start < 0 or window_end >= len(signal):
                continue
            if normal == 1:
                tpeak = np.argmax(signal[window_start:window_end+1])
                TPEAK_vector[i] = window_start + tpeak
            else:
                tpeak = np.argmin(signal[window_start:window_end+1])
                TPEAK_vector[i] = window_start + tpeak
        else:
            if len(pos_neg) == 1 and len(pos_pos) == 0:
                peak_idx = I_ext_neg[pos_neg[0]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 1
            elif len(pos_neg) == 0 and len(pos_pos) > 0:
                peak_idx = I_ext_pos[pos_pos[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 0
            elif len(pos_neg) > 1 and abs(wt_lvl[I_ext_neg[pos_neg[-1]]]) > 5 * abs(wt_lvl[I_ext_neg[pos_neg[-2]]]):
                peak_idx = I_ext_neg[pos_neg[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 1
            elif (i > 0 and len(pos_neg) > 1 and
                I_ext_neg[pos_neg[-1]] + start_idx - FPT[i, 5] > 1.4 * np.mean(TPEAK_vector[:i] - FPT[:i, 5]) and
                I_ext_neg[pos_neg[-2]] + start_idx - FPT[i, 5] < 1.4 * np.mean(TPEAK_vector[:i] - FPT[:i, 5])):
                peak_idx = I_ext_neg[pos_neg[-2]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 1
            elif wt_lvl[I_ext_pos[pos_pos[-1]]] > 5 * abs(wt_lvl[I_ext_neg[pos_neg[-1]]]):
                peak_idx = I_ext_pos[pos_pos[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 0
            elif (abs(wt_lvl[I_ext_pos[pos_pos[-1]]] - iso) > 1.5 * abs(wt_lvl[I_ext_neg[pos_neg[-1]]] - iso) and
                abs(wt_lvl_prev[I_ext_pos[pos_pos[-1]]] - iso) > 5 * abs(wt_lvl_prev[I_ext_neg[pos_neg[-1]]] - iso)):
                peak_idx = I_ext_pos[pos_pos[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 0
            else:
                peak_idx = I_ext_neg[pos_neg[-1]]
                TPEAK_vector[i] = peak_idx + start_idx
                normal = 1

            window_start = TPEAK_vector[i] - round(0.04 * samplerate)
            window_end = TPEAK_vector[i] + round(0.04 * samplerate)
            if window_start < 0 or window_end >= len(signal):
                continue
            if normal == 1:
                tpeak = np.argmin(signal[window_start:window_end+1])
                TPEAK_vector[i] = window_start + tpeak
            else:
                tpeak = np.argmax(signal[window_start:window_end+1])
                TPEAK_vector[i] = window_start + tpeak
    
    TON_vector = np.full_like(TPEAK_vector, np.nan)
    TOFF_vector = np.full_like(TPEAK_vector, np.nan)
    threshold_distribution = 0.3

    for i in range(len(FPT)):
        L_width = int(max(1, round(TPEAK_vector[i] - FPT[i,5] - 0.025 * samplerate)))
        if i == len(FPT) - 1 or (FPT[i+1,5] - FPT[i,5]) >= next_val:
            if i == 0 or (FPT[i,5] - FPT[i-1,5]) >= next_val:
                R_width = round(0.2 * samplerate)
            else:
                R_width = max(1, round(0.5 * (FPT[i,5] - TPEAK_vector[i-1])))
        else:
            R_width = max(1, round(0.5 * (FPT[i+1,5] - TPEAK_vector[i])))

        if TPEAK_vector[i] - L_width < FPT[i,7]:
            L_width = int(TPEAK_vector[i] - FPT[i,7])

        if i < len(FPT) - 1 and TPEAK_vector[i] + R_width > intervalSigmoid[i+1,0]:
            R_width = intervalSigmoid[i+1,0] - TPEAK_vector[i]

        iso = signal_prefiltered[int(isoPosition[0]) if i == 0 else int(isoPosition[i-1])]

        if L_width < 2 or R_width < 2 or (TPEAK_vector[i] + R_width) > Dx.shape[0]:
            TON_vector[i] = FPT[i,7] + round(0.075 * samplerate)
            TOFF_vector[i] = TPEAK_vector[i] + round(0.075 * samplerate)
        else:
            left_start = int(TPEAK_vector[i] - L_width)
            left_end = int(TPEAK_vector[i])
            right_start = int(TPEAK_vector[i])
            right_end = int(TPEAK_vector[i] + R_width)

            wt_lvl = Dx[left_start:left_end, lvl]
            wt_lvl_inv = -wt_lvl
            peaks_on1, _ = find_peaks(wt_lvl)
            peaks_on2, _ = find_peaks(wt_lvl_inv)

            wt_lvl1 = Dx[left_start:left_end, lvl-1]
            wt_lvl1_inv = -wt_lvl1
            peaks_on1a, _ = find_peaks(wt_lvl1)
            peaks_on2a, _ = find_peaks(wt_lvl1_inv)

            loco_on_lvl = np.concatenate((peaks_on1, peaks_on2)) + left_start
            loco_on_lvl1 = np.concatenate((peaks_on1a, peaks_on2a)) + left_start

            # TPEAK
            loco_on_lvl = loco_on_lvl[(TPEAK_vector[i] - loco_on_lvl) > round(0.06 * samplerate)]
            loco_on_lvl1 = loco_on_lvl1[(TPEAK_vector[i] - loco_on_lvl1) > round(0.04 * samplerate)]

            loco_on_lvl = np.sort(loco_on_lvl)
            loco_on_lvl1 = np.sort(loco_on_lvl1)

            wt_lvl_r = Dx[right_start:right_end, lvl]
            wt_lvl_r_inv = -wt_lvl_r
            peaks_off1, _ = find_peaks(wt_lvl_r)
            peaks_off2, _ = find_peaks(wt_lvl_r_inv)

            wt_lvl1_r = Dx[right_start:right_end, lvl-1]
            wt_lvl1_r_inv = -wt_lvl1_r
            peaks_off1a, _ = find_peaks(wt_lvl1_r)
            peaks_off2a, _ = find_peaks(wt_lvl1_r_inv)

            loco_off_lvl = np.concatenate((peaks_off1, peaks_off2)) + right_start
            loco_off_lvl1 = np.concatenate((peaks_off1a, peaks_off2a)) + right_start

            loco_off_lvl = loco_off_lvl[(loco_off_lvl - TPEAK_vector[i]) > round(0.08 * samplerate)]
            loco_off_lvl1 = loco_off_lvl1[(loco_off_lvl1 - TPEAK_vector[i]) > round(0.04 * samplerate)]

            loco_off_lvl = np.sort(loco_off_lvl)
            loco_off_lvl1 = np.sort(loco_off_lvl1)

            Dy_density = np.abs(Dx[left_start:right_end, lvl-1])
            Dy_distribution_L = np.cumsum(Dy_density[:L_width] / np.sum(Dy_density[:L_width]))
            Dy_distribution_R = np.cumsum(Dy_density[L_width:] / np.sum(Dy_density[L_width:]))

            # Ton
            ton_idx = np.where(Dy_distribution_L >= threshold_distribution)[0]
            if ton_idx.size > 0:
                TON = TPEAK_vector[i] - L_width + ton_idx[0]
            else:
                TON = TPEAK_vector[i] - round(80 * samplerate / 1000)

            # TON_vector
            if loco_on_lvl.size == 0:
                if loco_on_lvl1.size > 0:
                    if len(loco_on_lvl1) > 1 and (abs(loco_on_lvl1[-2] - TON) < abs(loco_on_lvl1[-1] - TON) or abs(signal[loco_on_lvl1[-1]]) > 0.5 * abs(signal[TPEAK_vector[i]])):
                        TON_vector[i] = loco_on_lvl1[-2]
                    else:
                        TON_vector[i] = loco_on_lvl1[-1]
                else:
                    if FPT[i,7] + round(0.075 * samplerate) - TPEAK_vector[i] < 0.05 * samplerate:
                        TON_vector[i] = TPEAK_vector[i] - L_width
                    else:
                        TON_vector[i] = FPT[i,7] + round(0.075 * samplerate)
            elif len(loco_on_lvl) > 1 and signal[TPEAK_vector[i]] < iso and (Dx[loco_on_lvl[-2], 4] > iso or abs(Dx[loco_on_lvl[-2], 4]) < abs(10 * iso)):
                TON_vector[i] = loco_on_lvl[-2]
            elif len(loco_on_lvl1) > 1 and len(loco_on_lvl1) < 4 and abs(loco_on_lvl1[-1] - TON) < abs(loco_on_lvl[-1] - TON) and len(loco_on_lvl) == 1 and loco_on_lvl[-1] - FPT[i,7] < round(0.06 * samplerate):
                TON_vector[i] = loco_on_lvl1[-1]
            else:
                TON_vector[i] = loco_on_lvl[-1]

            # Toff
            toff_idx = np.where(Dy_distribution_R >= 1 - threshold_distribution)[0]
            if toff_idx.size > 0:
                TOFF = TPEAK_vector[i] - 1 + toff_idx[0]
            else:
                TOFF = TPEAK_vector[i] - 1 + round(80 * samplerate / 1000)

            if loco_off_lvl.size == 0:
                if loco_off_lvl1.size > 0:
                    if len(loco_off_lvl1) > 1 and (abs(loco_off_lvl1[1] - TOFF) < abs(loco_off_lvl1[0] - TOFF) or abs(signal[loco_off_lvl1[0]]) > 0.5 * abs(signal[TPEAK_vector[i]])):
                        TOFF_vector[i] = loco_off_lvl1[1]
                    else:
                        TOFF_vector[i] = loco_off_lvl1[0]
                else:
                    TOFF_vector[i] = TPEAK_vector[i] + round(0.075 * samplerate)
            elif loco_off_lvl1.size == 0:
                TOFF_vector[i] = loco_off_lvl[0]
            elif (loco_off_lvl[0] + round(0.04 * samplerate) < len(signal) and loco_off_lvl1[0] + round(0.04 * samplerate) < len(signal) and
                abs(loco_off_lvl[0] - TOFF) < round(0.02 * samplerate) and
                abs(np.sum(np.diff(signal[loco_off_lvl[0]:loco_off_lvl[0] + round(0.04 * samplerate)]))) < 3 * abs(np.sum(np.diff(signal[loco_off_lvl1[0]:loco_off_lvl1[0] + round(0.04 * samplerate)])))) or \
                abs(TPEAK_vector[i] - loco_off_lvl1[0]) < 0.6 * np.nanmean(TOFF_vector - TPEAK_vector) or \
                abs(TPEAK_vector[i] - loco_off_lvl1[0]) > 1.4 * np.nanmean(TOFF_vector - TPEAK_vector):
                TOFF_vector[i] = loco_off_lvl[0]
            else:
                TOFF_vector[i] = loco_off_lvl1[0]

    FPT[:, 9] = TON_vector
    FPT[:, 10] = TPEAK_vector
    FPT[:, 11] = TOFF_vector

    # Lk
    if np.all(FPT[:, 9] != 0) and np.all(FPT[:, 7] != 0):
        k = 0.5
        FPT[:, 8] = np.round(k * FPT[:, 9] + (1 - k) * FPT[:, 7])
    elif np.all(FPT[:, 9] != 0) and np.all(FPT[:, 6] != 0):
        k = 0.55
        FPT[:, 8] = np.round(k * FPT[:, 9] + (1 - k) * FPT[:, 6])
    else:
        k = 0.6
        FPT[:, 8] = np.round(k * FPT[:, 9] + (1 - k) * FPT[:, 5])

    print('Done')

    return FPT
