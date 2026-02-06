import pyloudnorm as pyln
import numpy as np
import librosa
import tempfile
import math
import soundfile
import bisect
from utils import get_pitch, get_ppg, do_samoye, audio_sync_normalize, best_shift
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks
from time_shift import optimal_shift_bounded
from time_shift_inliers import max_inliers_shift_bounded
from dtw import get_dtw, dtw_upsample

def get_items_in_range(data, start, end):
    left = bisect.bisect_left(data, start)
    right = bisect.bisect_right(data, end)

    for x in data[left:right]:
        yield x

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
    # 先归一化到-15 LUFS
    loudness = meter.integrated_loudness(data)
    data = pyln.normalize.loudness(data, loudness, -15.0)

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

def get_second_available_lufs(wav_path, ref_path, min_lufs=-40):
    lufs_wav = calc_lufs_per_second(wav_path)
    lufs_ref = calc_lufs_per_second(ref_path)
    res = []
    for i in range(min(len(lufs_wav), len(lufs_ref))):
        if lufs_wav[i] > min_lufs and lufs_ref[i] > min_lufs:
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

def load_f0_file(f0_path, return_tags=False):
    tag = []
    f0 = []
    with open(f0_path, "r", encoding="utf-8") as f:
        f0_lines = f.readlines()
        for line in f0_lines:
            line_arr = line.strip().split(",")
            f0.append(int(line_arr[1]))
            tag.append(line_arr[0])
    if return_tags:
        return f0, tag
    else:
        return f0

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
        f0_image_out_path=None,
        use_dtw_match=False,
    ):
    if isinstance(time_shift, str):
        if time_shift == "auto" or time_shift == "segmatch":
            # 自动对齐
            # 此模式下f0_ref_path和f0_wav_path无效
            f0_ref_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
            f0_wav_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
            try:
                f0_ref_path = f0_ref_temp.name
                print("Generating f0 for ref_wave_path:", ref_wave_path, "->", f0_ref_path)
                get_pitch(ref_wave_path, f0_ref_path)
                f0_wav_path = f0_wav_temp.name
                print("Generating f0 for wav_wave_path:", wav_wave_path, "->", f0_wav_path)
                get_pitch(wav_wave_path, f0_wav_path)
                lufs_avail = get_second_available_lufs(wav_wave_path, ref_wave_path)
                f0_wav_ori = load_f0_file(f0_wav_path)
                f0_ref_ori = load_f0_file(f0_ref_path)
                f0_wav_avail = []
                f0_ref_avail = []
                for i in range(min(len(f0_wav_ori), len(f0_ref_ori))):
                        lufs_index = i//100
                        if f0_wav_ori[i] > 0 and f0_ref_ori[i] > 0 and lufs_index < len(lufs_avail) and lufs_avail[lufs_index]:
                            f0_wav_avail.append(math.log(f0_wav_ori[i])/math.log(2))
                            f0_ref_avail.append(math.log(f0_ref_ori[i])/math.log(2))
                        else:
                            f0_wav_avail.append(0)
                            f0_ref_avail.append(0)
                # 查找峰
                peaks_wav, props_wav = find_peaks(
                    np.array(f0_wav_avail),
                    height=0,          # 可改成例如 height=50 过滤低F0
                    distance=5,        # 峰之间至少隔5帧
                    prominence=0.4       # 峰必须有一定“凸出度”
                )

                peaks_ref, props_ref = find_peaks(
                    np.array(f0_ref_avail),
                    height=0,
                    distance=5,
                    prominence=0.4
                )

                peaks_wav_second = [float(x/100) for x in peaks_wav]
                peaks_ref_second = [float(x/100) for x in peaks_ref]
                # print("Detected peaks in peaks_wav_second (seconds):", peaks_wav_second)
                # print("Detected peaks in peaks_ref_second (seconds):", peaks_ref_second)
                try:
                    time_shift_global = optimal_shift_bounded(peaks_wav_second, peaks_ref_second, k_max=2, k_min=-2)
                except Exception as e:
                    print("Error in optimal_shift_bounded:", e)
                    time_shift_global = 0
                print("Calculated optimal time shift (seconds):", time_shift_global)
                if time_shift == "segmatch":
                    
                    # 应用到peaks_wav
                    for i in range(len(peaks_wav)):
                        peaks_wav[i] += time_shift_global*100
                        peaks_wav_second[i] += time_shift_global
                    
                    # 计算lufs_avail中的连续空白段
                    loud_status = []
                    current_status = False
                    current_seg_start_at = 0
                    
                    # lufs_avail往两边扩充1
                    lufs_avail_filled = [False] * len(lufs_avail)
                    for i in range(len(lufs_avail)):
                        lufs_avail_filled[i] = lufs_avail[i]
                        if i>= 1 and lufs_avail[i-1]:
                            lufs_avail_filled[i] = True
                        if i+1 < len(lufs_avail) and lufs_avail[i+1]:
                            lufs_avail_filled[i] = True
                    lufs_avail = lufs_avail_filled

                    for i in range(len(lufs_avail)):
                        if lufs_avail[i]!= current_status:
                            loud_status.append((current_seg_start_at, i, current_status))
                            current_status = lufs_avail[i]
                            current_seg_start_at = i
                    if current_seg_start_at != len(lufs_avail):
                        loud_status.append((current_seg_start_at, len(lufs_avail), current_status))
                    print("Detected loud segments:", loud_status)

                    # 切片音频
                    global_wav, sr = librosa.load(wav_wave_path, sr=None, mono=True)
                    time_shift_samples = int(time_shift_global * sr)
                    if time_shift_samples > 0:
                        global_wav = np.concatenate((np.zeros(time_shift_samples), global_wav))
                    elif time_shift_samples < 0:
                        global_wav = np.concatenate((global_wav[-time_shift_samples:], np.zeros(-time_shift_samples)))
                    
                    # global_ref, sr = librosa.load(ref_wave_path, sr=sr, mono=True)
                    
                    for i in range(len(loud_status)):
                        if loud_status[i][2] == False:
                            continue
                        move_space_before = sr
                        move_space_after = sr
                        if i > 0:
                            left_seg = loud_status[i-1]
                            assert left_seg[2] == False
                            move_space_before = sr * (left_seg[1]-left_seg[0])
                        elif i == 0:
                            move_space_before = 0
                        if i < len(loud_status)-1:
                            right_seg = loud_status[i+1]
                            assert right_seg[2] == False
                            move_space_after = sr * (right_seg[1]-right_seg[0])
                        print(f"move_seg: begin={loud_status[i][0]},",
                              f"end={loud_status[i][1]},",
                              f"left={move_space_before/sr},",
                              f"right={move_space_after/sr},",
                              f"len={loud_status[i][1]-loud_status[i][0]}")
                        
                        # 找到范围内的peak
                        # wav_ref = global_ref[loud_status[i][0]*sr:loud_status[i][1]*sr]
                        # wav_ori = global_wav[loud_status[i][0]*sr:loud_status[i][1]*sr]
                        
                        seg_peaks_ref = []
                        seg_peaks_wav = []
                        for seg_peak_ref in get_items_in_range(peaks_ref_second, loud_status[i][0], loud_status[i][1]):
                            seg_peaks_ref.append(seg_peak_ref*sr)
                        for seg_peak_wav in get_items_in_range(peaks_wav_second, loud_status[i][0], loud_status[i][1]):
                            seg_peaks_wav.append(seg_peak_wav*sr)
                        
                        # print("peaks_ref:", [item / sr for item in seg_peaks_ref])
                        # print("peaks_wav:", [item / sr for item in seg_peaks_wav])

                        # 计算移动距离
                        # seg_shift = round(
                        #         optimal_shift_bounded(
                        #         seg_peaks_wav, 
                        #         seg_peaks_ref, 
                        #         -min(move_space_before, sr), 
                        #         min(move_space_after, sr)))
                        seg_shift = round(
                            max_inliers_shift_bounded(
                            seg_peaks_wav, 
                            seg_peaks_ref, 
                            0.1*sr, 
                            -min(move_space_before, sr), 
                            min(move_space_after, sr))[0])
                        
                        copy_source_begin = loud_status[i][0]*sr
                        copy_source_end = loud_status[i][1]*sr
                        copy_target_begin = loud_status[i][0]*sr + seg_shift
                        copy_target_end = loud_status[i][1]*sr + seg_shift
                        copy_seg_size = copy_source_end - copy_source_begin
                        print(f"seg_shift={seg_shift} copy: ({copy_source_begin}, {copy_source_end}) -> ({copy_target_begin}, {copy_target_end})")
                        
                        # 采样点必须是整数索引
                        src_begin = int(copy_source_begin)
                        src_end   = int(copy_source_end)
                        dst_begin = int(copy_target_begin)
                        dst_end   = int(copy_target_end)

                        length = src_end - src_begin
                        if length <= 0:
                            continue

                        # 边界保护（防止越界崩溃）
                        n = len(global_wav)
                        if src_begin < 0 or src_end > n or dst_begin < 0 or dst_end > n:
                            print("skip: out of range")
                            continue

                        # ========== 双指针 memmove ==========
                        # 情况1：目标在源右侧且区间重叠 → 反向复制
                        if dst_begin > src_begin and dst_begin < src_end:
                            i = length - 1
                            while i >= 0:
                                global_wav[dst_begin + i] = global_wav[src_begin + i]
                                i -= 1

                        # 情况2：其它情况 → 正向复制
                        else:
                            i = 0
                            while i < length:
                                global_wav[dst_begin + i] = global_wav[src_begin + i]
                                i += 1
                    
                    #写入文件
                    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as temp_file:
                        tmp_wav_wave_path = temp_file.name
                        soundfile.write(tmp_wav_wave_path, global_wav, sr)
                        render_f0_replace_shifted(
                            ref_wave_path=ref_wave_path,
                            wav_wave_path=tmp_wav_wave_path,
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
                            f0_image_out_path=f0_image_out_path,
                            use_dtw_match=use_dtw_match,
                        )


                else:
                    render_f0_replace_shift(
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
                        time_shift=time_shift_global,
                        use_L1_optimize=use_L1_optimize,
                        shift_full_octave=shift_full_octave,
                        spk_wave_path=spk_wave_path,
                        f0_shift_out_path=f0_shift_out_path,
                        f0_image_out_path=f0_image_out_path,
                        use_dtw_match=use_dtw_match,
                    )
            finally:
                f0_ref_temp.close()
                f0_wav_temp.close()
    
    elif isinstance(time_shift, float):
        render_f0_replace_shift(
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
            time_shift=time_shift,
            use_L1_optimize=use_L1_optimize,
            shift_full_octave=shift_full_octave,
            spk_wave_path=spk_wave_path,
            f0_shift_out_path=f0_shift_out_path,
            f0_image_out_path=f0_image_out_path,
            use_dtw_match=use_dtw_match,
        )
    else:
        raise ValueError(f"Invalid time_shift type: {type(time_shift)}")

def render_f0_replace_shift(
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
        f0_image_out_path=None,
        use_dtw_match=False,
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
                f0_image_out_path=f0_image_out_path,
                use_dtw_match=use_dtw_match,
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
            f0_image_out_path=f0_image_out_path,
            use_dtw_match=use_dtw_match,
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
        f0_image_out_path=None,
        use_dtw_match=False,
        dump_peaks=False
    ):
    # 生成临时 f0 文件
    f0_ref_temp = None
    f0_wav_temp = None
    f0_out_temp = None
    f0_match_temp = None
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
    
    # 生成临时ppg文件
    ppg_ref_temp = None
    ppg_wav_temp = None
    ppg_wav_path = None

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
                    f0_wav_ori = load_f0_file(f0_wav_path)
                    f0_ref_ori = load_f0_file(f0_ref_path)
                    print("render_f0_replace: f0_wav_ori:", len(f0_wav_ori), "f0_ref_ori:", len(f0_ref_ori))
                    f0_wav_avail = []
                    f0_ref_avail = []
                    f0_wav_with_mute = []
                    f0_ref_with_mute = []
                    lufs_avail = get_second_available_lufs(wav_wave_path, ref_wave_path)
                    # print(len(lufs_avail), len(f0_wav_ori), len(f0_ref_ori))
                    for i in range(min(len(f0_wav_ori), len(f0_ref_ori))):
                        lufs_index = i//100
                        if f0_wav_ori[i] > 0 and f0_ref_ori[i] > 0 and lufs_index < len(lufs_avail) and lufs_avail[lufs_index]:
                            f0_wav_value = math.log(f0_wav_ori[i])/math.log(2)
                            f0_ref_value = math.log(f0_ref_ori[i])/math.log(2)
                            f0_wav_avail.append(f0_wav_value)
                            f0_ref_avail.append(f0_ref_value)
                            f0_wav_with_mute.append(f0_wav_value)
                            f0_ref_with_mute.append(f0_ref_value)
                        else:
                            f0_wav_with_mute.append(0)
                            f0_ref_with_mute.append(0)

                            
                    if available_note_ratio > 0:
                        print("render_f0_replace: available_note_ratio =", available_note_ratio)
                        # 只取前 available_note_ratio 的音符
                        f0_wav_avail = f0_wav_avail[:int(len(f0_ref_avail) * available_note_ratio)]
                        f0_ref_avail = f0_ref_avail[:int(len(f0_ref_avail) * available_note_ratio)]

                    print("render_f0_replace: available f0 count:", len(f0_wav_avail))
                    # 尝试多个八度偏移，选择L1距离最小的那个
                    if f0_image_out_path is not None:
                        # drawing_f0_wav = f0_wav_avail
                        # drawing_f0_ref = f0_ref_avail
                        drawing_f0_wav = f0_wav_with_mute
                        drawing_f0_ref = f0_ref_with_mute
                        if dump_peaks:
                            peaks_wav, props_wav = find_peaks(
                                np.array(drawing_f0_wav),
                                height=0,          # 可改成例如 height=50 过滤低F0
                                distance=5,        # 峰之间至少隔5帧
                                prominence=0.4       # 峰必须有一定“凸出度”
                            )

                            peaks_ref, props_ref = find_peaks(
                                np.array(drawing_f0_ref),
                                height=0,
                                distance=5,
                                prominence=0.4
                            )
                            # print("Found peaks in f0_wav_avail at indices:", peaks_wav)
                            # print("Found peaks in f0_ref_avail at indices:", peaks_ref)

                        plt.figure(figsize=(80, 6))
                        ax = plt.gca()
                        ax.xaxis.set_major_locator(MultipleLocator(10))
                        ax.xaxis.set_minor_locator(MultipleLocator(1))
                        plt.plot(np.arange(len(drawing_f0_wav)) * 0.01, drawing_f0_wav, label='f0_wav_avail')
                        plt.plot(np.arange(len(drawing_f0_ref)) * 0.01, drawing_f0_ref, label='f0_ref_avail')

                        if dump_peaks:
                            # 标出 wav 的峰
                            plt.scatter(
                                peaks_wav * 0.01,
                                np.array(drawing_f0_wav)[peaks_wav],
                                marker='o',
                                s=30,
                                label='wav peaks'
                            )

                            # 标出 ref 的峰
                            plt.scatter(
                                peaks_ref * 0.01,
                                np.array(drawing_f0_ref)[peaks_ref],
                                marker='x',
                                s=30,
                                label='ref peaks'
                            )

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
                
                if use_dtw_match:
                    ppg_ref_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True)
                    ppg_ref_path = ppg_ref_temp.name
                    ppg_wav_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True)
                    ppg_wav_path = ppg_wav_temp.name
                    get_ppg(ref_wave_path, ppg_ref_path)
                    get_ppg(wav_wave_path, ppg_wav_path)
                    f0_map = get_dtw(ppg_wav_path, ppg_ref_path)
                    f0_map = dtw_upsample(f0_map)
                    # 读取f0_wav_path
                    f0_wav_values, f0_wav_tags = load_f0_file(f0_wav_path, return_tags=True)
                    f0_ref_values = load_f0_file(f0_ref_path)
                    print("render_f0_replace_shifted: f0_wav:", len(f0_wav_values), "f0_map:", len(f0_map))

                    for i in range(len(f0_wav_values)):
                        if i<len(f0_map):
                            mapping_value = f0_map[i]
                            if mapping_value >= 0 and mapping_value < len(f0_ref_values):
                                f0_wav_values[i] = f0_ref_values[mapping_value]
                                
                    # 保存f0_wav_values
                    with open(f0_out_path, "w") as f:
                        for i in range(len(f0_wav_values)):
                            f0 = int(f0_wav_values[i])
                            if f0 > 0:
                                f0 = round(f0 * freq_shift)
                            f.write(f"{f0_wav_tags[i]},{f0}\n")

                    print("render_f0_replace_shifted: f0 match success")
                else:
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
                do_samoye(wav_wave_path, spk_wave_path, wav_wave_path_temp.name, shift=shift, pit_path=f0_out_path, ppg_path=ppg_wav_path)
            else:
                do_samoye(wav_wave_path, spk_wave_path, wav_wave_path_temp.name, shift=shift, pit_path=f0_ref_path, ppg_path=ppg_wav_path)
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
        if ppg_wav_temp is not None:
            ppg_wav_temp.close()
        if ppg_ref_temp is not None:
            ppg_ref_temp.close()
        if f0_match_temp is not None:
            f0_match_temp.close()
