import math

import numpy as np
import pywt
from scipy.signal import decimate

from ECG_High_Filter import ECG_High_Filter
from ECG_Low_Filter import ECG_Low_Filter
from Sync_R_Peaks import Sync_R_Peaks


# Inputs:
#   signal: 1D ECG signal
#   samplerate: sampling frequency (Hz)
# Output:
#   FPT: fiducial point table. R peaks are in column index 5.
def QRS_Detection(signal, samplerate):
    eps = 1e-10
    mute = 0

    if mute == 0:
        print("Detecting R Peaks...")

    if all(abs(signal) < eps):
        print("The signal values are too small to process. Returning empty FPT table")
        FPT = []
        return

    highpass_frequency = 0.5
    lowpass_frequency = 30
    signal = ECG_High_Filter(signal[np.newaxis, :], samplerate, highpass_frequency)
    signal = ECG_Low_Filter(signal, samplerate, lowpass_frequency)

    fdownsample = 400
    flagdownsample = False

    if samplerate > fdownsample:
        oldsamplerate = samplerate
        oldsignal = signal

        r = int(np.floor(samplerate / fdownsample))
        signal = decimate(signal, r)
        samplerate = samplerate / r
        flagdownsample = True

    x = int(np.ceil(math.log2(samplerate / 2 / 30)))
    if x < 1:
        x = 1

    signal = signal.squeeze()
    signal_length = len(signal)

    # Calculate target SWT length as power-of-two size.
    next_pow2 = math.ceil(math.log2(signal_length))
    if math.log2(signal_length) == next_pow2:
        l = 2 ** (next_pow2 + 1)
    else:
        l = 2 ** next_pow2

    l1 = int(np.floor((l - len(signal)) / 2))
    l2 = l - len(signal) - l1

    # Symmetric extension equivalent to MATLAB wextend operations.
    ecg_w = np.pad(signal, (0, l1), mode="symmetric")
    ecg_w = np.pad(ecg_w, (l2, 0), mode="symmetric")

    # SWT detail level extraction.
    coeffs = pywt.swt(ecg_w, wavelet="haar", level=x)
    Dx = coeffs[x - 1][1]
    Dx = Dx[l2 : len(Dx) - l1]

    # Repeat SWT on flipped signal and combine.
    ecg_w_flip = ecg_w[::-1]
    coeffs_flip = pywt.swt(ecg_w_flip, wavelet="haar", level=x)
    Dx2 = coeffs_flip[x - 1][1]
    Dx2 = Dx2[::-1]
    Dx2 = Dx2[l2 : len(Dx2) - l1]

    Dx = np.abs(Dx + Dx2)
    Dx = Dx / np.std(Dx)

    saturation = np.quantile(Dx, 0.99)
    Dx = np.minimum(Dx, saturation)

    Thbegin = 1
    Thend = np.quantile(Dx, 0.95) / saturation
    threshold = np.linspace(Thbegin, Thend, 20)

    Tl = 3
    nrep = 3
    R_Cell = [None] * Tl

    for j in range(nrep):
        NR_vec = np.zeros(len(threshold))

        n1 = int(np.floor(samplerate * Tl))
        n2 = int(np.floor(len(signal) / n1) - 1)

        rms_Dx_base = np.zeros((len(Dx), 1))
        for i in range(n2 + 1):
            if n2 == 0:
                val = np.quantile(Dx[int(round(0.1 * samplerate)) : len(Dx) - int(round(0.1 * samplerate))], 0.95)
                rms_Dx_base[:, 0] = val
            else:
                if i == 0:
                    val = np.quantile(Dx[int(round(0.1 * samplerate)) : n1], 0.95)
                    rms_Dx_base[0:n1, 0] = val
                elif i == n2:
                    val = np.quantile(Dx[i * n1 : len(Dx) - int(round(0.1 * samplerate))], 0.95)
                    rms_Dx_base[i * n1 :, 0] = val
                else:
                    val = np.quantile(Dx[i * n1 : (i + 1) * n1], 0.95)
                    rms_Dx_base[i * n1 : (i + 1) * n1, 0] = val

        for H in range(len(threshold)):
            if H == len(threshold) - 1:
                mt = np.argmin(np.diff(NR_vec[:H]))
                rms_Dx = threshold[mt] * rms_Dx_base
            else:
                rms_Dx = threshold[H] * rms_Dx_base

            candidates_Dx = Dx > rms_Dx.flatten()
            Can_Sig_Dx = np.zeros_like(Dx, dtype=int)
            Can_Sig_Dx[candidates_Dx] = 1
            Can_Sig_Dx[0] = 0
            Can_Sig_Dx[-1] = 0

            # Start/end boundaries of candidate blocks.
            i_idx = np.arange(len(Can_Sig_Dx) - 1)
            Bound_A = np.where((Can_Sig_Dx[i_idx] == 0) & (Can_Sig_Dx[i_idx + 1] > 0))[0] + 1
            Bound_B = np.where((Can_Sig_Dx[i_idx] > 0) & (Can_Sig_Dx[i_idx + 1] == 0))[0]

            # Merge blocks closer than 0.1s.
            while len(Bound_A) > 1 and np.min((Bound_A[1:] - Bound_B[:-1]) / samplerate) < 0.1:
                ind = np.where((Bound_A[1:] - Bound_B[:-1]) / samplerate < 0.1)[0]
                Bound_B = np.delete(Bound_B, ind)
                Bound_A = np.delete(Bound_A, ind + 1)

            # Remove too short or too long blocks.
            ind = ((Bound_B - Bound_A) / samplerate < 5e-3) | ((Bound_B - Bound_A) / samplerate > 0.25)
            Bound_B = np.delete(Bound_B, np.where(ind)[0])
            Bound_A = np.delete(Bound_A, np.where(ind)[0])

            NR_vec[H] = len(Bound_A)

            if H > 0:
                dNR = NR_vec[H] - NR_vec[H - 1]
                if dNR <= 0 or H == len(threshold) - 1:
                    if len(Bound_A) == 0 or len(Bound_B) == 0 or Bound_A.ndim == 0 or Bound_B.ndim == 0:
                        continue
                    Tl = np.quantile(np.diff(Bound_A) / samplerate, 0.98) * 4
                    break

        # Use block centers as preliminary R peaks.
        QRS_pos = 0.5 * (Bound_A + Bound_B)
        R_Cell[j] = np.round(QRS_pos).astype(int)

    # Build FPT cells for synchronization.
    FPT_Cell = [None] * len(R_Cell)
    for i in range(len(R_Cell)):
        FPT_Cell[i] = np.zeros((len(R_Cell[i]), 13))
        FPT_Cell[i][:, 5] = R_Cell[i]

    FPT_Synced, _ = Sync_R_Peaks(FPT_Cell, samplerate)
    R_Synced = FPT_Synced[:, 5]

    # Restore original sampling if downsampled.
    if flagdownsample:
        samplerate = oldsamplerate
        signal = oldsignal.squeeze()
        R_Synced = R_Synced * r

    if len(R_Synced) == 0:
        print("Warning: No QRS complexes were found. Returning an empty FPT table")
        FPT = np.array([])
        return

    # Build QRS windows and remove boundary-invalid beats.
    WB = int(round(0.05 * samplerate))
    valid_mask = (R_Synced - WB >= 1) & (R_Synced + WB <= len(signal))
    R_Synced = R_Synced[valid_mask]
    if len(R_Synced) == 0:
        print("Warning: No valid QRS windows remained after boundary check. Returning an empty FPT table")
        return np.array([])

    QRS_region = np.column_stack((R_Synced - WB, R_Synced + WB))
    FPT = np.zeros((len(R_Synced), 13))

    if len(R_Synced) < 3:
        print("Warning: Too little QRS complexes were detected. Returning an empty FPT table")
        FPT = np.array([])
        return

    RPOS_vector = np.zeros(len(FPT))
    QPOS_vector = np.zeros(len(FPT))
    SPOS_vector = np.zeros(len(FPT))

    dsignal = np.diff(signal)
    i = np.arange(len(dsignal) - 1)

    I_ext = np.where(
        ((dsignal[i] >= 0) & (dsignal[i + 1] < 0))
        | ((dsignal[i] < 0) & (dsignal[i + 1] >= 0))
    )[0] + 1

    # Dominant QRS morphology estimation.
    RR = np.diff(R_Synced)
    if len(RR) >= 2:
        X = np.column_stack((RR[:-1], RR[1:]))
        SCORE = (
            X - np.array([np.mean(X[:, 0]), np.mean(X[:, 1])])
        ) @ (1 / np.sqrt(2) * np.array([[1, -1], [1, 1]]))

        D1 = np.abs(SCORE[:, 0])
        Thl1 = 2.5 * np.std(D1)
        index_mask = (SCORE[:, 0] >= -Thl1) & (SCORE[:, 1] <= 0)
        Ind_QRS_normal = np.where(index_mask)[0] + 1
    else:
        Ind_QRS_normal = np.array([], dtype=int)

    # MATLAB-style trimming can empty short sequences.
    if Ind_QRS_normal.size > 2:
        Ind_QRS_normal = Ind_QRS_normal[1:-1]
    else:
        Ind_QRS_normal = np.arange(1, len(R_Synced) - 1, dtype=int)

    valid_indices = []
    for idx in Ind_QRS_normal:
        center = int(R_Synced[idx])
        left = center - WB
        right = center + WB + 1
        if left >= 0 and right <= len(signal):
            valid_indices.append(idx)

    # Fallback: use all valid beats if normal-beat set is empty.
    if len(valid_indices) == 0:
        for idx in range(len(R_Synced)):
            center = int(R_Synced[idx])
            left = center - WB
            right = center + WB + 1
            if left >= 0 and right <= len(signal):
                valid_indices.append(idx)

    if len(valid_indices) == 0:
        print("Warning: No valid QRS template windows were found. Returning an empty FPT table")
        return np.array([])

    QRS_Matrix = np.zeros((2 * WB + 1, len(valid_indices)))
    MP = np.zeros((len(valid_indices), 2))

    for k, idx in enumerate(valid_indices):
        center = int(R_Synced[idx])
        seg = signal[center - WB : center + WB + 1]
        QRS_Matrix[:, k] = seg
        MP[k, :] = [np.max(seg), np.min(seg)]

    Th11 = np.quantile(MP[:, 0], 0.25)
    Th12 = np.quantile(MP[:, 0], 0.75)
    Th21 = np.quantile(MP[:, 1], 0.25)
    Th22 = np.quantile(MP[:, 1], 0.75)

    mask = (
        (MP[:, 0] >= Th11)
        & (MP[:, 0] <= Th12)
        & (MP[:, 1] >= Th21)
        & (MP[:, 1] <= Th22)
    )
    QRS_Matrix_selected = QRS_Matrix[:, mask]

    if QRS_Matrix_selected.size == 0:
        Template = np.mean(QRS_Matrix, axis=1)
    else:
        Template = np.mean(QRS_Matrix_selected, axis=1)

    R_type = np.sign(np.max(Template) + np.min(Template))

    # Criteria for biphasic and M/W-like QRS handling.
    biph_crit = 2 / 5
    w_crit = 9 / 10

    for i in range(len(RPOS_vector)):
        tmp_ZC = np.where(
            (I_ext >= QRS_region[i, 0] - WB) & (I_ext <= QRS_region[i, 1] + WB)
        )[0]

        if tmp_ZC.size == 0:
            RPOS_vector[i] = round((QRS_region[i, 0] + QRS_region[i, 1]) / 2)
            QPOS_vector[i] = QRS_region[i, 0]
            SPOS_vector[i] = QRS_region[i, 1]

        elif tmp_ZC.size == 1:
            RPOS_vector[i] = I_ext[tmp_ZC[0]]
            QPOS_vector[i] = QRS_region[i, 0]
            SPOS_vector[i] = QRS_region[i, 1]

        else:
            amplitude = signal[I_ext[tmp_ZC]]
            index_sorted = np.argsort(amplitude)
            amplitude_sorted = amplitude[index_sorted]

            if min(
                abs(amplitude_sorted[0] / amplitude_sorted[-1]),
                abs(amplitude_sorted[-1] / amplitude_sorted[0]),
            ) > biph_crit:

                if R_type >= 0:
                    if abs(amplitude_sorted[-2] / amplitude_sorted[-1]) < w_crit:
                        RPOS_vector[i] = I_ext[tmp_ZC[index_sorted[-1]]]
                        Qpeak = index_sorted[-1] - 1
                        Speak = index_sorted[-1] + 1
                    else:
                        RPOS_vector[i] = min(
                            I_ext[tmp_ZC[index_sorted[-1]]],
                            I_ext[tmp_ZC[index_sorted[-2]]],
                        )
                        Qpeak = min(index_sorted[-2], index_sorted[-1]) - 1
                        Speak = max(index_sorted[-2], index_sorted[-1]) + 1

                else:
                    if abs(amplitude_sorted[1] / amplitude_sorted[0]) < w_crit:
                        RPOS_vector[i] = I_ext[tmp_ZC[index_sorted[0]]]
                        Qpeak = index_sorted[0] - 1
                        Speak = index_sorted[0] + 1
                    else:
                        RPOS_vector[i] = min(
                            I_ext[tmp_ZC[index_sorted[0]]],
                            I_ext[tmp_ZC[index_sorted[1]]],
                        )
                        Qpeak = min(index_sorted[1], index_sorted[0]) - 1
                        Speak = max(index_sorted[1], index_sorted[0]) + 1

                if Qpeak >= 0:
                    QPOS_vector[i] = I_ext[tmp_ZC[Qpeak]]
                else:
                    QPOS_vector[i] = RPOS_vector[i] - WB

                if Speak < tmp_ZC.size:
                    SPOS_vector[i] = I_ext[tmp_ZC[Speak]]
                else:
                    SPOS_vector[i] = RPOS_vector[i] + WB

            elif abs(amplitude_sorted[-1]) > abs(amplitude_sorted[0]):
                if abs(amplitude_sorted[-2] / amplitude_sorted[-1]) < w_crit:
                    RPOS_vector[i] = I_ext[tmp_ZC[index_sorted[-1]]]
                    Qpeak = index_sorted[-1] - 1
                    Speak = index_sorted[-1] + 1
                else:
                    RPOS_vector[i] = min(
                        I_ext[tmp_ZC[index_sorted[-1]]],
                        I_ext[tmp_ZC[index_sorted[-2]]],
                    )
                    Qpeak = min(index_sorted[-1], index_sorted[-2]) - 1
                    Speak = max(index_sorted[-1], index_sorted[-2]) + 1

                if Qpeak >= 0:
                    QPOS_vector[i] = I_ext[tmp_ZC[Qpeak]]
                else:
                    QPOS_vector[i] = RPOS_vector[i] - WB

                if Speak < tmp_ZC.size:
                    SPOS_vector[i] = I_ext[tmp_ZC[Speak]]
                else:
                    SPOS_vector[i] = RPOS_vector[i] + WB

            else:
                if abs(amplitude_sorted[1] / amplitude_sorted[0]) < w_crit:
                    RPOS_vector[i] = I_ext[tmp_ZC[index_sorted[0]]]
                    Qpeak = index_sorted[0] - 1
                    Speak = index_sorted[0] + 1
                else:
                    RPOS_vector[i] = min(
                        I_ext[tmp_ZC[index_sorted[0]]],
                        I_ext[tmp_ZC[index_sorted[1]]],
                    )
                    Qpeak = min(index_sorted[1], index_sorted[0]) - 1
                    Speak = max(index_sorted[1], index_sorted[0]) + 1

                if Qpeak >= 0:
                    QPOS_vector[i] = I_ext[tmp_ZC[Qpeak]]
                else:
                    QPOS_vector[i] = RPOS_vector[i] - WB

                if Speak < tmp_ZC.size:
                    SPOS_vector[i] = I_ext[tmp_ZC[Speak]]
                else:
                    SPOS_vector[i] = RPOS_vector[i] + WB

    donoff = round(25e-3 * samplerate)
    QRSonPOS_vector = QPOS_vector - donoff
    QRSoffPOS_vector = SPOS_vector + donoff

    # Final boundary checks.
    if len(R_Synced) > 0:
        if QRSonPOS_vector[0] < 1:
            QRSonPOS_vector[0] = 1
        if QRSoffPOS_vector[-1] > len(signal):
            QRSoffPOS_vector[-1] = len(signal)

        if QPOS_vector[0] < 2:
            QPOS_vector[0] = 2
        if SPOS_vector[-1] > len(signal) - 1:
            SPOS_vector[-1] = len(signal) - 1

    # Fill FPT columns: [QRSon, Q, R, S, QRSoff] at indices [3..7].
    FPT[:, 3] = QRSonPOS_vector
    FPT[:, 4] = QPOS_vector
    FPT[:, 5] = RPOS_vector
    FPT[:, 6] = SPOS_vector
    FPT[:, 7] = QRSoffPOS_vector

    # Remove beats with RR < 250 ms.
    remove = np.where(np.diff(FPT[:, 5]) / samplerate < 0.25)[0]
    FPT = np.delete(FPT, remove + 1, axis=0)

    if mute == 0:
        print("Done")

    return FPT
