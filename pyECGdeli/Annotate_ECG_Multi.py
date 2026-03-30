from QRS_Detection import QRS_Detection
from Sync_Beats import Sync_Beats
from T_Detection import T_Detection
from P_Detection import P_Detection
import matplotlib.pyplot as plt

def Annotate_ECG_Multi(signal,samplerate):

    is_debug = False

    NOC = signal.shape[0]

    flagemptyFPT = 0
    FPT_Cell = []
    for i in range(NOC):
        res = QRS_Detection(signal[i,:],samplerate)
        FPT_Cell.append(res)
        if len(res) == 0:
            flagemptyFPT += 1

    print(FPT_Cell)

    if flagemptyFPT == NOC:
        FPT_MultiChannel=[]
        print('Warning: Too little QRS komplexes detected. Returning an empty FPT table')
        return

    if is_debug:

        plt.figure(figsize=(12, 6))
        plt.plot(signal[1, :], 'b-', linewidth=0.8, label='ECG Signal Lead 2')
        fpt = FPT_Cell[1]
        n_beats = fpt.shape[0]
        for beat_idx in range(n_beats):
            plt.scatter(fpt[beat_idx, 5], signal[1, int(fpt[beat_idx, 5])], color='r', marker='o', s=50, label='R Peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 3], signal[1, int(fpt[beat_idx, 3])], color='g', marker='^', s=50, label='QRS on' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 4], signal[1, int(fpt[beat_idx, 4])], color='b', marker='s', s=50, label='Q Peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 6], signal[1, int(fpt[beat_idx, 6])], color='m', marker='D', s=50, label='S Peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 7], signal[1, int(fpt[beat_idx, 7])], color='c', marker='x', s=50, label='QRS off' if beat_idx == 0 else "")

        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.title('ECG Annotation Points')
        plt.legend()
        plt.savefig('R_Peaks.png')
        plt.close()

    FPT_MultiChannel, FPT_Cell = Sync_Beats(FPT_Cell, samplerate)
    if len(FPT_MultiChannel) == 0:
        print('Warning: Too little QRS komplexes were detected. Returning an empty FPT table')
        return

    for i in range(NOC):
        FPT_Cell[i]=T_Detection(signal[i, :],samplerate,FPT_Cell[i])
        FPT_Cell[i]=P_Detection(signal[i, :],samplerate,FPT_Cell[i])
    
    if is_debug:
        plt.figure(figsize=(12, 6))
        plt.plot(signal[1, :], 'b-', linewidth=0.8, label='ECG Signal Lead 2')
        fpt = FPT_Cell[1]
        n_beats = fpt.shape[0]
        for beat_idx in range(n_beats - 1):
            plt.scatter(fpt[beat_idx, 5], signal[1, int(fpt[beat_idx, 5])], color='r', marker='o', s=50, label='R Peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 3], signal[1, int(fpt[beat_idx, 3])], color='g', marker='^', s=50, label='QRS on' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 4], signal[1, int(fpt[beat_idx, 4])], color='b', marker='s', s=50, label='Q Peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 6], signal[1, int(fpt[beat_idx, 6])], color='m', marker='D', s=50, label='S Peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 7], signal[1, int(fpt[beat_idx, 7])], color='c', marker='x', s=50, label='QRS off' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 9], signal[1, int(fpt[beat_idx, 9])], color='g', marker='o', s=50, label='T on' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 10], signal[1, int(fpt[beat_idx, 10])], color='y', marker='*', s=50, label='T peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 11], signal[1, int(fpt[beat_idx, 11])], color='r', marker='x', s=50, label='T off' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 0], signal[1, int(fpt[beat_idx, 0])], color='b', marker='D', s=50, label='P on' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 1], signal[1, int(fpt[beat_idx, 1])], color='c', marker='*', s=50, label='P peak' if beat_idx == 0 else "")
            plt.scatter(fpt[beat_idx, 2], signal[1, int(fpt[beat_idx, 2])], color='m', marker='o', s=50, label='P off' if beat_idx == 0 else "")

        plt.xlabel('Time (s)')
        plt.ylabel('Amplitude')
        plt.title('ECG Annotation Points')
        plt.legend()
        plt.show()
        plt.close()

        exit()

    FPT_MultiChannel,FPT_Cell = Sync_Beats(FPT_Cell, samplerate)

    return FPT_MultiChannel,FPT_Cell
