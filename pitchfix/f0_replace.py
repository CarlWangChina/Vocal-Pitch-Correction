import pyloudnorm as pyln
import numpy as np
import librosa
import tempfile
import math
import soundfile
from utils import get_pitch, do_samoye, audio_sync_normalize, best_shift
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt

def kmeans_pitch(pitch_list):
    pitch = np.array(pitch_list).reshape(-1, 1)

    # 防御性检查
    if len(pitch) < 2:
        return float(pitch[0])

    kmeans = KMeans(
        n_clusters=2,
        random_state=0,
        n_init="auto"
    )
    kmeans.fit(pitch)

    centers = kmeans.cluster_centers_.flatten()
    labels = kmeans.labels_

    # 对中心排序（低音在前，高音在后）
    centers_sorted = np.sort(centers)

    # 默认策略：取较小的中心（更可能是真实基频）
    return float(centers_sorted[0])

def calc_lufs_per_second(wav_path):
    data, rate = soundfile.read(wav_path)
    if data.ndim > 1:
        data = np.mean(data, axis=1)  # 转单声道

    meter = pyln.Meter(rate)  # ITU-R BS.1770
    total_seconds = int(len(data) / rate)

    lufs_map = {}
    for sec in range(total_seconds):
        start = sec * rate
        end = (sec + 1) * rate
        block = data[start:end]
        if len(block) < rate * 0.5:  # 太短就跳过
            continue
        loudness = meter.integrated_loudness(block)
        lufs_map[sec] = loudness

    return lufs_map

def get_second_available_lufs(wav_path, ref_path):
    lufs_wav = calc_lufs_per_second(wav_path)
    lufs_ref = calc_lufs_per_second(ref_path)
    res = []
    for i in range(min(len(lufs_wav), len(lufs_ref))):
        if lufs_wav[i] > -40 and lufs_ref[i] > -40:
            res.append(True)
        else:
            res.append(False)
    return res
        

def get_f0_delta(
        f0_ref_path, 
        f0_wav_path, 
        ref_wave_path,
        method="weighted_mean", #使用 "mean" 或 "median"
        available_note_ratio=0.6, #纳入参考的音符比例（小于等于0表示所有的都使用）
        ):
    with open(f0_ref_path, "r", encoding="utf-8") as f:
        f0_ref_lines = f.readlines()
    with open(f0_wav_path, "r", encoding="utf-8") as f:
        f0_wav_lines = f.readlines()
    f0_ref_list_ori = [int(line.strip().split(",")[1]) for line in f0_ref_lines]
    f0_wav_list_ori = [int(line.strip().split(",")[1]) for line in f0_wav_lines]
    
    f0_ref_list = []
    f0_wav_list = []
    for i in range(min(len(f0_wav_list_ori), len(f0_ref_list_ori))):
        if f0_ref_list_ori[i] > 0 and f0_wav_list_ori[i] > 0:
            f0_ref_list.append(f0_ref_list_ori[i])
            f0_wav_list.append(f0_wav_list_ori[i])
    print("Valid f0 count:", len(f0_ref_list), len(f0_wav_list_ori), len(f0_ref_list_ori))
    if available_note_ratio > 0:
        # 只取前 available_note_ratio 的音符
        f0_ref_list = f0_ref_list[:int(len(f0_ref_list) * available_note_ratio)]
        f0_wav_list = f0_wav_list[:int(len(f0_wav_list) * available_note_ratio)]
    if method == "mean":
        f0_ref = np.mean(f0_ref_list)
        f0_wav = np.mean(f0_wav_list)
    elif method == "median":
        f0_ref = np.median(f0_ref_list)
        f0_wav = np.median(f0_wav_list)
    elif method == "weighted_mean":
        # 读取参考音频
        wav_ref, sr_ref = librosa.load(ref_wave_path, sr=None, mono=True)

        meter = pyln.Meter(sr_ref)

        block_size = 65536
        loudness_weights = []

        # 分块计算响度
        for i in range(0, len(wav_ref), block_size):
            block = wav_ref[i:i + block_size]
            if len(block) < sr_ref * 0.1:
                continue  # pyloudnorm 对极短片段不稳定，直接跳过

            try:
                loudness = meter.integrated_loudness(block)
            except Exception:
                continue

            weight = loudness + 70
            if weight < 0:
                weight = 0.0

            loudness_weights.append(weight)

        if len(loudness_weights) == 0:
            raise RuntimeError("No valid loudness blocks computed")

        loudness_weights = np.array(loudness_weights, dtype=np.float64)

        # 将响度块映射到 f0 帧
        num_f0 = len(f0_ref_list)
        num_blocks = len(loudness_weights)
        print("num_f0:", num_f0, "num_blocks:", num_blocks)

        # 每个响度块对应多少个 f0 帧
        block_len = num_f0 / num_blocks

        f0_weights = np.zeros(num_f0, dtype=np.float64)
        for i in range(num_blocks):
            start = int(round(i * block_len))
            end = int(round((i + 1) * block_len))
            f0_weights[start:end] = loudness_weights[i]

        # 防止全 0
        if np.sum(f0_weights) <= 0:
            raise RuntimeError("All loudness weights are zero, f0_weights=" + str(f0_weights))

        f0_ref = np.sum(np.array(f0_ref_list) * f0_weights) / np.sum(f0_weights)
        f0_wav = np.sum(np.array(f0_wav_list) * f0_weights) / np.sum(f0_weights)
    
    elif method == "kmeans":
        # 将音频的 MIDI 音高（midi_pitches）进行 K-Means 聚类（n_clusters=2）。
        # 对聚类中心进行排序，取较小的中心点（centers_sorted[0]）作为主歌/稳定段落的参考音高。
        f0_ref = kmeans_pitch(f0_ref_list)
        f0_wav = kmeans_pitch(f0_wav_list)
    
    else:
        raise ValueError(f"Unknown method: {method}")
    print(f"ref: {f0_ref}, wav: {f0_wav}")
    return math.log(f0_wav / f0_ref)/math.log(2)

def render_f0_replace(
        ref_wave_path,
        wav_wave_path,
        out_wave_path,
        f0_ref_path=None,
        f0_wav_path=None,
        f0_out_path=None,
        use_f0_compare=False,
        compare_method="mean",
        available_note_ratio=0.8,
        shift=0,
        time_shift=0,
        use_L1_optimize=False, # 启用L1优化（防止最终输出结果八度错误的问题）
        shift_full_octave=False,
        spk_wave_path=None,
        f0_shift_out_path=None,
        f0_image_out_path=None
    ):
    if time_shift != 0:
        wav, sr = librosa.load(wav_wave_path, sr=None, mono=True)
        time_shift_samples = int(time_shift * sr)
        if time_shift_samples > 0:
            wav = np.concatenate((np.zeros(time_shift_samples), wav))
        elif time_shift_samples < 0:
            wav = np.concatenate((wav[-time_shift_samples:], np.zeros(-time_shift_samples)))
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_file:
            wav_wave_path = temp_file.name
            soundfile.write(wav_wave_path, wav, sr)
            print(f"Applied time shift: {time_shift} seconds ({time_shift_samples} samples) to {wav_wave_path}")
            render_f0_replace_shifted(
                ref_wave_path=ref_wave_path,
                wav_wave_path=wav_wave_path,
                out_wave_path=out_wave_path,
                f0_ref_path=f0_ref_path,
                f0_wav_path=f0_wav_path,
                f0_out_path=f0_out_path,
                use_f0_compare=use_f0_compare,
                compare_method=compare_method,
                available_note_ratio=available_note_ratio,
                shift=shift,
                use_L1_optimize=use_L1_optimize,
                shift_full_octave=shift_full_octave,
                spk_wave_path=spk_wave_path,
                f0_shift_out_path=f0_shift_out_path,
                f0_image_out_path=f0_image_out_path
            )
    else:
        render_f0_replace_shifted(
            ref_wave_path=ref_wave_path,
            wav_wave_path=wav_wave_path,
            out_wave_path=out_wave_path,
            f0_ref_path=f0_ref_path,
            f0_wav_path=f0_wav_path,
            f0_out_path=f0_out_path,
            use_f0_compare=use_f0_compare,
            compare_method=compare_method,
            available_note_ratio=available_note_ratio,
            shift=shift,
            use_L1_optimize=use_L1_optimize,
            shift_full_octave=shift_full_octave,
            spk_wave_path=spk_wave_path,
            f0_shift_out_path=f0_shift_out_path,
            f0_image_out_path=f0_image_out_path
        )

def render_f0_replace_shifted(
        ref_wave_path,
        wav_wave_path,
        out_wave_path,
        f0_ref_path=None,
        f0_wav_path=None,
        f0_out_path=None,
        use_f0_compare=False,
        compare_method="mean",
        available_note_ratio=0.8,
        shift=0,
        use_L1_optimize=False, # 启用L1优化（防止最终输出结果八度错误的问题）
        shift_full_octave=False,
        spk_wave_path=None,
        f0_shift_out_path=None,
        f0_image_out_path=None
    ):
    # 生成临时 f0 文件
    f0_ref_temp = None
    f0_wav_temp = None
    f0_out_temp = None
    if spk_wave_path is None:
        spk_wave_path = wav_wave_path
    if f0_ref_path is None:
        f0_ref_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
        f0_ref_path = f0_ref_temp.name
        print("Generating f0 for ref_wave_path:", ref_wave_path, "->", f0_ref_path)
        get_pitch(ref_wave_path, f0_ref_path)
    if f0_wav_path is None:
        f0_wav_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
        f0_wav_path = f0_wav_temp.name
        print("Generating f0 for wav_wave_path:", wav_wave_path, "->", f0_wav_path)
        get_pitch(wav_wave_path, f0_wav_path)
    if f0_out_path is None:
        f0_out_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
        f0_out_path = f0_out_temp.name

    print("render_f0_replace: f0_ref_path:", f0_ref_path)
    print("render_f0_replace: f0_wav_path:", f0_wav_path)
    print("render_f0_replace: f0_out_path:", f0_out_path)
    
    try:
        with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as wav_wave_path_temp:
            if use_f0_compare:
                if not use_L1_optimize:
                    f0_delta = get_f0_delta(
                        f0_ref_path,
                        f0_wav_path,
                        ref_wave_path=ref_wave_path,
                        method=compare_method,
                        available_note_ratio=available_note_ratio
                    )
                else:
                    print("render_f0_replace: use_L1_optimize")
                    #现在原音频和新音频都有了f0，可以计算L1距离
                    f0_wav_ori = []
                    with open(f0_wav_path, "r", encoding="utf-8") as f:
                        f0_wav_lines = f.readlines()
                        for line in f0_wav_lines:
                            f0_wav_ori.append(int(line.strip().split(",")[1]))
                    f0_ref_ori = []
                    with open(f0_ref_path, "r", encoding="utf-8") as f:
                        f0_ref_lines = f.readlines()
                        for line in f0_ref_lines:
                            f0_ref_ori.append(int(line.strip().split(",")[1]))
                    f0_wav_avail = []
                    f0_ref_avail = []
                    lufs_avail = get_second_available_lufs(wav_wave_path, ref_wave_path)
                    # print(len(lufs_avail), len(f0_wav_ori), len(f0_ref_ori))
                    for i in range(min(len(f0_wav_ori), len(f0_ref_ori))):
                        lufs_index = i//100
                        if f0_wav_ori[i] > 0 and f0_ref_ori[i] > 0 and lufs_index < len(lufs_avail) and lufs_avail[lufs_index]:
                            f0_wav_avail.append(math.log(f0_wav_ori[i])/math.log(2))
                            f0_ref_avail.append(math.log(f0_ref_ori[i])/math.log(2))
                            
                    if available_note_ratio > 0:
                        print("render_f0_replace: available_note_ratio =", available_note_ratio)
                        # 只取前 available_note_ratio 的音符
                        f0_wav_avail = f0_wav_avail[:int(len(f0_ref_avail) * available_note_ratio)]
                        f0_ref_avail = f0_ref_avail[:int(len(f0_ref_avail) * available_note_ratio)]

                    print("render_f0_replace: available f0 count:", len(f0_wav_avail))
                    # 尝试多个八度偏移，选择L1距离最小的那个
                    if f0_image_out_path is not None:
                        plt.plot(f0_wav_avail, label='f0_wav_avail')
                        plt.plot(f0_ref_avail, label='f0_ref_avail')

                        plt.legend()
                        plt.xlabel('index')
                        plt.ylabel('value')
                        plt.title('Array Comparison')
                        plt.savefig(f0_image_out_path)
                        plt.close()

                    f0_delta = best_shift(f0_wav_avail, f0_ref_avail)

                if shift_full_octave:
                    print("render_f0_replace: f0_delta:", f0_delta)
                    octave_shift = round(f0_delta)
                    print("render_f0_replace: octave_shift:", octave_shift)
                    freq_shift = 2 ** octave_shift
                    print("render_f0_replace: freq_shift:", freq_shift)
                else:
                    print("render_f0_replace: f0_delta:", f0_delta ," (", f0_delta * 12, "semitones )")
                    freq_shift = 2 ** f0_delta
                if f0_shift_out_path is not None:
                    with open(f0_shift_out_path, "w", encoding="utf-8") as f:
                        f.write(str(f0_delta))
                # 在f0_out_path中生成新的f0文件
                with open(f0_ref_path, "r", encoding="utf-8") as f:
                    f0_ref_lines = f.readlines()
                with open(f0_out_path, "w", encoding="utf-8") as f:
                    for line in f0_ref_lines:
                        time, f0 = line.strip().split(",")
                        f0 = int(f0)
                        if f0 > 0:
                            f0 = round(f0 * freq_shift)
                        f.write(f"{time},{f0}\n")
                do_samoye(wav_wave_path, spk_wave_path, wav_wave_path_temp.name, shift=shift, pit_path=f0_out_path)
            else:
                do_samoye(wav_wave_path, spk_wave_path, wav_wave_path_temp.name, shift=shift, pit_path=f0_ref_path)
            audio_sync_normalize(wav_wave_path_temp.name, wav_wave_path, out_wave_path)
            print("render sync normalize done:", out_wave_path)
            # with tempfile.NamedTemporaryFile(suffix=".txt", delete=True) as tmp_out_f0:
            #     get_pitch(out_wave_path, tmp_out_f0.name)
            #     f0_out_temp_path = tmp_out_f0.name
            #     print("out_f0_delta:", get_f0_delta(f0_ref_path, f0_out_temp_path, ref_wave_path) * 12)
    finally:
        if f0_ref_temp is not None:
            f0_ref_temp.close()
        if f0_wav_temp is not None:
            f0_wav_temp.close()
        if f0_out_temp is not None:
            f0_out_temp.close()
