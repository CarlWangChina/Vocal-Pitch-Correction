
from scipy.optimize import linear_sum_assignment
from scipy.spatial.distance import cdist
import matplotlib.pyplot as plt
import librosa
import numpy as np

def plot_dtw(dist_mtx, path, out_path=None):
    plt.figure(figsize=(20, 20))

    # 距离矩阵热力图
    plt.imshow(dist_mtx.T, origin='lower', aspect='auto', cmap='magma')
    plt.colorbar(label="Cosine Distance")

    # DTW路径
    path = np.array(path)
    plt.plot(path[:, 0], path[:, 1], color='cyan', linewidth=1)

    plt.xlabel("Wav Frames")
    plt.ylabel("Ref Frames")
    plt.title("DTW Alignment Path")
    
    if out_path:
        plt.savefig(out_path, dpi=200, bbox_inches='tight')
    else:
        plt.show()

    plt.close()

def dtw_upsample(dtw_list):
    # 把网格放大两倍
    res = []
    for i in range(len(dtw_list)):
        res.append(dtw_list[i]*2)
        res.append(dtw_list[i]*2 + 1)
    return res

def get_dtw(wav_tensor_path, ref_tensor_path, max_shift_sec=10.0, frame_hop_sec=0.02):
    wav_tensor = np.load(wav_tensor_path, allow_pickle=True)
    ref_tensor = np.load(ref_tensor_path, allow_pickle=True)
    print("get_dtw:", wav_tensor.shape, ref_tensor.shape)
    # ppg20毫秒一个采样点
    # 测试18秒到98秒的dtw
    # wav_tensor = wav_tensor[18 * 1000 // 20:98 * 1000 // 20]
    # ref_tensor = ref_tensor[18 * 1000 // 20:98 * 1000 // 20]
    dist_mtx = cdist(wav_tensor, ref_tensor, metric="cosine")
    # print(dist_mtx.shape)
    D, wp = librosa.sequence.dtw(
        C=dist_mtx,
        step_sizes_sigma=[(1,1), (2,1), (1,2)]
    )
    # plot_dtw(dist_mtx, wp, out_path="dtw.png")
    # print(wp)
    wav_time_map = [None for _ in range(len(wav_tensor))]
    for item in wp:
        if wav_time_map[item[0]] is None:
            wav_time_map[item[0]] = int(item[1])
    # 填补None
    for i in range(len(wav_time_map)):
        if wav_time_map[i] is None:
            if i == 0:
                wav_time_map[i] = 0
            else:
                wav_time_map[i] = wav_time_map[i-1]

    # print(wav_time_map)
    return np.array(wav_time_map)
