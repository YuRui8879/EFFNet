import numpy as np
import math
import pywt
from scipy.signal import convolve
from Remove_QRST import Remove_QRST
from sklearn.decomposition import PCA

def search_p(filteredsignal, wt_max, samplerate, take_wt_max):
    """
    Function to find peaks of P wave.
    Search in a small interval around the maximum of the wavelet transform (wt_max)
    for a maximum or minimum value in the filtered signal.
    
    Parameters:
    - filteredsignal: 1D numpy array of the filtered ECG signal.
    - wt_max: array-like with at least 5 elements,
              wt_max[0]: position index (int),
              wt_max[2]: sign indicator (+1 or -1),
              wt_max[3]: left boundary of search interval,
              wt_max[4]: right boundary of search interval
    - samplerate: sampling rate in Hz
    - take_wt_max: flag, if 1 take max of WT directly
    
    Returns:
    - p: numpy array with 5 elements:
      p[0]: detected peak position (index),
      p[1]: signal value at detected peak,
      p[2]: sign indicator,
      p[3]: left boundary,
      p[4]: right boundary
    """

    p_width = round(0.1 * samplerate / 4)
    p = np.zeros(5)
    p[2] = wt_max[2]
    p[3] = wt_max[3]
    p[4] = wt_max[4]

    if take_wt_max == 1:
        p[0] = int(wt_max[0])
        if 0 <= p[0] < len(filteredsignal):
            p[1] = filteredsignal[int(p[0])]
    else:
        wt_pos = int(wt_max[0])
        if wt_pos != 0 and np.sign(wt_max[2]) == 1:
            # Maximum search
            if wt_pos - p_width < 0:
                # MATLAB: 1:wt_max(1)+(p_width) -> Python: 0:wt_pos+p_width
                segment = filteredsignal[0:int(wt_pos + p_width)]
                rel_pos = np.argmax(segment)  # Python0-based
                # MATLAB: wt_max(1)-abs(wt_max(1)-(p_width))+p(1,1)-1
                # = wt_pos - abs(wt_pos - p_width) + rel_pos
                p[0] = wt_pos - abs(wt_pos - p_width) + rel_pos
            elif wt_pos + p_width > len(filteredsignal):
                # MATLAB: wt_max(1)-(p_width):end -> Python: wt_pos-p_width:len(filteredsignal)
                segment = filteredsignal[int(wt_pos - p_width):len(filteredsignal)]
                rel_pos = np.argmax(segment)
                # MATLAB: wt_max(1)-(p_width)+p(1,1)-1 = wt_pos - p_width + (rel_pos+1) - 1
                p[0] = wt_pos - p_width + rel_pos
            else:
                # MATLAB: wt_max(1)-(p_width):wt_max(1)+(p_width)
                segment = filteredsignal[int(wt_pos - p_width):int(wt_pos + p_width + 1)]
                rel_pos = np.argmax(segment)
                p[0] = wt_pos - p_width + rel_pos
            
            p[1] = filteredsignal[int(p[0])]

        elif wt_pos != 0 and np.sign(wt_max[2]) == -1:
            # Minimum search
            if wt_pos - p_width < 0:
                segment = filteredsignal[0:int(wt_pos + p_width)]
                rel_pos = np.argmin(segment)
                p[0] = wt_pos - abs(wt_pos - p_width) + rel_pos
            elif wt_pos + p_width > len(filteredsignal):
                segment = filteredsignal[int(wt_pos - p_width):len(filteredsignal)]
                rel_pos = np.argmin(segment)
                p[0] = wt_pos - p_width + rel_pos
            else:
                segment = filteredsignal[int(wt_pos - p_width):int(wt_pos + p_width + 1)]
                rel_pos = np.argmin(segment)
                p[0] = wt_pos - p_width + rel_pos
            
            p[1] = filteredsignal[int(p[0])]

        elif wt_pos == 0:
            p[0] = round((p[4] - p[3]) / 2) + p[3]
            if 0 <= p[0] < len(filteredsignal):
                p[1] = filteredsignal[int(p[0])]

    return p

def dsearchn(points, query):
    points = np.array(points)
    query = np.array(query)
    return np.abs(points - query).argmin()

def gaussian_kernel(length, sigma):
    """fspecial('gaussian',[length,1],sigma)"""
    x = np.arange(length) - (length - 1) / 2
    kernel = np.exp(-(x**2) / (2 * sigma**2))
    kernel /= kernel.sum()
    return kernel

def nextpow2(n):
    """Return next power of 2 greater than or equal to n."""
    return int(np.ceil(np.log2(n)))

def P_Detection(signal, samplerate, FPT):
    print('Detecting P Waves...')

    take_wt_max=1

    highpass_frequency=1
    lowpass_frequency=15

    filteredsignal=signal[:, np.newaxis]

    sigmaf = highpass_frequency
    sigma = samplerate / (2 * np.pi * sigmaf)
    length_Gauss = 2 * int(round(4 * sigma)) + 1

    h = -gaussian_kernel(length_Gauss, sigma)
    mid = (length_Gauss - 1) // 2
    h[mid] += 1

    for i in range(filteredsignal.shape[1]):
        filteredsignal[:, i] = convolve(filteredsignal[:, i], h, mode='same')

    sigmaf = lowpass_frequency
    sigma = samplerate / (2 * np.pi * sigmaf)
    length_Gauss = int(round(8 * sigma))
    h = gaussian_kernel(length_Gauss, sigma)

    for i in range(filteredsignal.shape[1]):
        filteredsignal[:, i] = convolve(filteredsignal[:, i], h, mode='same')

    replaced_signal, ant = Remove_QRST(filteredsignal.squeeze(), samplerate, FPT)

    x = int(np.floor(math.log2(samplerate/2/7)))
    if x<1:
        print('Very low sampling frequency')
        x=1
    
    length_rs = len(replaced_signal)
    np2 = nextpow2(length_rs)

    if np.log2(length_rs) == np2:
        l = 2 ** (np2 + 1)
    else:
        l = 2 ** np2

    l1 = (l - length_rs) // 2
    l2 = l - len(signal) - l1


    #  l1 
    ecg_w = np.pad(replaced_signal, (0, l1), mode='symmetric')
    #  l2 
    ecg_w = np.pad(ecg_w, (l2, 0), mode='symmetric')

    h_filter = np.array([1/8, 3/8, 3/8, 1/8])  # lowpass
    g_filter = np.array([0, -2, 2, 0])          # highpass

    #  SWT (Stationary Wavelet Transform)
    def swt_custom(signal, h, g, level):
        """Custom stationary wavelet transform."""
        length = len(signal)
        approx = signal.copy()
        details = []
        
        for i in range(level):
            h_up = np.zeros(len(h) + (len(h)-1)*(2**i - 1) if i > 0 else len(h))
            g_up = np.zeros(len(g) + (len(g)-1)*(2**i - 1) if i > 0 else len(g))
            
            if i == 0:
                h_up = h
                g_up = g
            else:
                for j in range(len(h)):
                    h_up[j * (2**i)] = h[j]
                for j in range(len(g)):
                    g_up[j * (2**i)] = g[j]
            
            approx_new = convolve(approx, h_up, mode='same')
            detail = convolve(approx, g_up, mode='same')
            
            approx = approx_new
            details.append(detail)
        
        return approx, details

    # WT
    _, details = swt_custom(ecg_w, h_filter, g_filter, x+1)
    Dx = details[x]
    Dx = Dx[l2: len(Dx)-l1]

    ecg_w_rev = ecg_w[::-1]
    _, details_rev = swt_custom(ecg_w_rev, h_filter, g_filter, x+1)
    Dx2 = details_rev[x]
    Dx2 = Dx2[::-1]
    Dx2 = Dx2[l2: len(Dx2)-l1]

    sum_sig = Dx + Dx2

    d_sum_sig = np.diff(sum_sig)
    d_filteredsignal = np.diff(filteredsignal.squeeze())

    # RR
    rpeak = FPT[:,5]
    r_before = np.roll(rpeak, 1)
    RRint = rpeak[1:] - r_before[1:]

    on = rpeak[:-1] + np.round(RRint * ant).astype(int) - int(35e-3 * samplerate)
    off = FPT[:,4] - int(35e-3 * samplerate)
    off = off[1:]

    off[off <= 0] = 1

    idx = np.where(on > off)[0]
    for i in idx:
        while on[i] >= off[i]:
            off[i] += int(10e-3 * samplerate)

    p = [ [None, None, None] for _ in range(len(off) - 1) ]

    for i in range(len(off) - 1):
        start_idx = int(rpeak[i])
        end_idx = int(rpeak[i+1])
        d_sum_sig_i = d_sum_sig[start_idx:end_idx]
        t = np.arange(len(d_sum_sig_i) - 1)

        pos_wt_max = np.where((d_sum_sig_i[t] >= 0) & (d_sum_sig_i[t+1] < 0))[0]
        neg_wt_max = np.where((d_sum_sig_i[t] < 0) & (d_sum_sig_i[t+1] >= 0))[0]

        all_wt_max = []
        for idx in pos_wt_max:
            pos = int(rpeak[i]) + idx
            all_wt_max.append([pos, sum_sig[pos], 1, on[i], off[i], 0])
        for idx in neg_wt_max:
            pos = int(rpeak[i]) + idx
            all_wt_max.append([pos, sum_sig[pos], -1, on[i], off[i], 0])

        if all_wt_max:
            all_wt_max = np.array(all_wt_max)
            all_wt_max[:, 5] = np.abs(all_wt_max[:, 1])
            
            # MATLAB: sortrows(all_wt_max,[-6 -1])
            sort_idx = np.lexsort((-all_wt_max[:, 0], -all_wt_max[:, 5]))
            all_wt_max = all_wt_max[sort_idx]
        else:
            all_wt_max = np.zeros((1, 6))
            all_wt_max[0, 3] = on[i]
            all_wt_max[0, 4] = off[i]

        p[i][1] = all_wt_max
        p[i][2] = 0

        if all_wt_max.size > 0 and all_wt_max[0, 0] != 0:
            # search_p
            p_wave = search_p(replaced_signal, all_wt_max[0], samplerate, take_wt_max)
            p[i][0] = p_wave
            n = 0
            j = all_wt_max.shape[0]

            if p_wave[0] != 0:
                pos_p = int(p_wave[0])
                if pos_p > 0 and pos_p < len(d_filteredsignal):
                    cond1 = (d_filteredsignal[pos_p-1] < 0 and d_filteredsignal[pos_p] >= 0)
                    cond2 = (d_filteredsignal[pos_p-1] > 0 and d_filteredsignal[pos_p] <= 0)
                    
                    if (not cond1 and not cond2) or pos_p <= on[i]:
                        while (not cond1 and not cond2) or pos_p <= on[i]:
                            n += 1
                            if n >= j:
                                zeros_arr = np.zeros(5)
                                zeros_arr[0] = round((off[i] - on[i]) / 2) + on[i]
                                zeros_arr[2] = all_wt_max[0, 2]
                                zeros_arr[3] = all_wt_max[0, 3]
                                zeros_arr[4] = all_wt_max[0, 4]
                                p[i][0] = zeros_arr
                                break
                            p_wave = search_p(replaced_signal, all_wt_max[n], samplerate, take_wt_max)
                            p[i][0] = p_wave
                            pos_p = int(p_wave[0])
                            if pos_p > 0 and pos_p < len(d_filteredsignal):
                                cond1 = (d_filteredsignal[pos_p-1] < 0 and d_filteredsignal[pos_p] >= 0)
                                cond2 = (d_filteredsignal[pos_p-1] > 0 and d_filteredsignal[pos_p] <= 0)
                            else:
                                break
        else:
            zeros_arr = np.zeros(5)
            zeros_arr[0] = round((off[i] - on[i]) / 2) + on[i]
            zeros_arr[2] = all_wt_max[0, 2] if all_wt_max.shape[1] > 2 else 0
            zeros_arr[3] = all_wt_max[0, 3]
            zeros_arr[4] = all_wt_max[0, 4]
            p[i][0] = zeros_arr

    p = np.array([row[0] for row in p])

    FPTp = np.zeros((p.shape[0], 4))
    FPTp[:,1] = p[:,0]

    numberofwaves = 50
    numberit = int(np.ceil(len(p) / numberofwaves))
    segmint = round(0.1 * samplerate / 2 * 3)

    for a in range(1, numberit+1):
        local_FPT = FPT[1:-1, :]
        if a == numberit:
            p_pos = p[(numberit-1)*numberofwaves : , :]
            local_FPT = local_FPT[(numberit-1)*numberofwaves : , :]
        else:
            p_pos = p[(a-1)*numberofwaves : a*numberofwaves , :]
            local_FPT = local_FPT[(a-1)*numberofwaves : a*numberofwaves , :]
        
        sp = p_pos.shape[0]
        p_pos = np.concatenate([p_pos, np.zeros((sp, 2))], axis=1)
        if sp > 1:
            segments_pos = np.zeros((sp, segmint*2 + 1))
            
            for i in range(sp):
                pos_center = int(p_pos[i, 0])
                left_idx = pos_center - segmint
                right_idx = pos_center + segmint
                
                if left_idx <= 0:
                    d = abs(left_idx)
                    segments_pos[i, :d+1] = sum_sig[d]
                    segments_pos[i, d+1:] = sum_sig[0:pos_center + segmint]
                elif right_idx >= len(sum_sig):
                    d = right_idx - len(sum_sig)
                    segments_pos[i, :len(sum_sig) - left_idx] = sum_sig[left_idx:]
                    segments_pos[i, len(sum_sig) - left_idx:] = sum_sig[-1]
                else:
                    segments_pos[i, :] = sum_sig[left_idx:right_idx + 1]
            
            # PCA
            pca = PCA(n_components=1)
            scores = pca.fit_transform(np.abs(segments_pos))
            # Mahalanobis
            mean_score = np.mean(scores, axis=0)
            cov_score = np.cov(scores.T)
            if cov_score == 0:
                cov_score = 1
            tsqreduced = np.sum((scores - mean_score)**2 / cov_score, axis=1)
            acc = tsqreduced <= (np.mean(tsqreduced) + np.std(tsqreduced))
            segments_fil = np.abs(segments_pos[acc])
            meansegments_pos = np.mean(segments_fil, axis=0)
            
            template_distribution = np.cumsum(np.abs(meansegments_pos)) / np.sum(np.abs(meansegments_pos))
            pon_indices = np.where(template_distribution >= 0.05)[0]
            poff_indices = np.where(template_distribution >= 0.85)[0]
            
            if len(pon_indices) > 0:
                pon_template = pon_indices[0]
            else:
                pon_template = 0
                
            if len(poff_indices) > 0:
                poff_template = poff_indices[0]
            else:
                poff_template = len(template_distribution) - 1
            
            chkvar = 3
            
            if pon_template >= segmint - 1:
                pon_template = segmint - round(50 * 1e-3 * samplerate)
            if poff_template <= segmint + 1:
                poff_template = segmint + round(50 * 1e-3 * samplerate)
            
            if poff_template > len(meansegments_pos):
                poff_template = len(meansegments_pos) - 1
            if pon_template < 0:
                pon_template = 0
            
            area_pwavetemp_plus = np.cumsum(np.abs(meansegments_pos[segmint+1:poff_template]))
            area_plus = np.cumsum(np.abs(meansegments_pos[segmint+1:]))
            area_pwavetemp_minus = np.cumsum(np.abs(meansegments_pos[pon_template:segmint]))
            area_minus = np.cumsum(np.abs(meansegments_pos[:segmint]))
            
            if len(area_minus) > 0 and area_minus[-1] != 0:
                thresh_minus = area_pwavetemp_minus[-1] / area_minus[-1] if len(area_pwavetemp_minus) > 0 else 0
            else:
                thresh_minus = 0
                
            if len(area_plus) > 0 and area_plus[-1] != 0:
                thresh_plus = area_pwavetemp_plus[-1] / area_plus[-1] if len(area_pwavetemp_plus) > 0 else 0
            else:
                thresh_plus = 0
            
            for i in range(sp):
                area_wave_minus = np.cumsum(np.abs(segments_pos[i, :segmint+1]))
                area_wave_plus = np.cumsum(np.abs(segments_pos[i, segmint+1:]))
                
                d_template_minus = np.diff(np.abs(segments_pos[i, :segmint+1]))
                d_template_plus = np.diff(np.abs(segments_pos[i, segmint+1:]))
                
                if len(area_wave_minus) > 0 and area_wave_minus[-1] > 0:
                    area_pon_indices = np.where(area_wave_minus >= area_wave_minus[-1] - (thresh_minus * area_wave_minus[-1]))[0]
                    if len(area_pon_indices) > 0:
                        area_pon = area_pon_indices[0]
                    else:
                        area_pon = 0
                else:
                    area_pon = 0
                
                t = np.arange(len(d_template_minus) - 1)
                inflpoint_minus = np.where((d_template_minus[t] >= 0) & (d_template_minus[t+1] < 0))[0]
                
                #  pon 
                if len(inflpoint_minus) > 0:
                    areainfl_pon = dsearchn(inflpoint_minus, area_pon)
                    p_pos[i, 5] = p_pos[i, 0] - segmint + inflpoint_minus[areainfl_pon]
                else:
                    p_pos[i, 5] = p_pos[i, 0] - segmint + area_pon
                
                if len(area_wave_plus) > 0 and area_wave_plus[-1] > 0:
                    area_poff_indices = np.where(area_wave_plus >= thresh_plus * area_wave_plus[-1])[0]
                    if len(area_poff_indices) > 0:
                        area_poff = area_poff_indices[0]
                    else:
                        area_poff = len(area_wave_plus) - 1
                else:
                    area_poff = 0
                
                t = np.arange(len(d_template_plus) - 1)
                inflpoint_plus = np.where((d_template_plus[t] >= 0) & (d_template_plus[t+1] < 0))[0]
                
                #  poff 
                if len(inflpoint_plus) > 0:
                    areainfl_poff = dsearchn(inflpoint_plus, area_poff)
                    p_pos[i, 6] = p_pos[i, 0] + inflpoint_plus[areainfl_poff] + 1
                else:
                    p_pos[i, 6] = p_pos[i, 0] + area_poff + 1
                
                if p_pos[i, 5] < 1:
                    p_pos[i, 5] = 1
                if p_pos[i, 6] > len(signal):
                    p_pos[i, 6] = len(signal)
                if p_pos[i, 6] > local_FPT[i, 4]:  # Q 
                    p_pos[i, 6] = local_FPT[i, 4] - round(30 * 1e-3 * samplerate)
            
            # FPTp
            for i in range(sp):
                indpos = np.where(FPTp[:, 1] == p_pos[i, 0])[0]
                if len(indpos) > 0:
                    FPTp[indpos[0], 0] = p_pos[i, 5]
                    FPTp[indpos[0], 2] = p_pos[i, 6]
                    FPTp[indpos[0], 3] = chkvar

    FPT[1:-1, 0:3] = FPTp[:, 0:3]

    medpr = round(np.median(FPT[1:-1, 6] - FPT[1:-1, 1]))    # MATLAB 7-2 -> Python 6-1
    medpron = round(np.median(FPT[1:-1, 6] - FPT[1:-1, 0]))  # 7-1
    medproff = round(np.median(FPT[1:-1, 6] - FPT[1:-1, 2])) # 7-3

    if FPT[0, 6] - medpron < 0:
        FPT[0, 0] = 1
        FPT[0, 1] = 2
        FPT[0, 2] = 3
    else:
        FPT[0, 0] = FPT[0, 6] - medpron
        FPT[0, 1] = FPT[0, 6] - medpr
        FPT[0, 2] = FPT[0, 6] - medproff

    FPT[-1, 0] = FPT[-1, 6] - medpron
    FPT[-1, 1] = FPT[-1, 6] - medpr
    FPT[-1, 2] = FPT[-1, 6] - medproff

    print('Done')

    return FPT
