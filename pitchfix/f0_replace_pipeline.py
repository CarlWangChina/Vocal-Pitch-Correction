import statistics

import pyloudnorm as pyln
import numpy as np
import librosa
import tempfile
import math
import soundfile
import bisect
from utils import do_samoye, audio_sync_normalize, loudness_match_ola_lufs, best_shift, compute_window_volume
from sklearn.cluster import KMeans
import numpy as np
import matplotlib.pyplot as plt
from matplotlib.ticker import MultipleLocator
from scipy.signal import find_peaks
from time_shift import optimal_shift_bounded
from time_shift_inliers import max_inliers_shift_bounded
from dtw import get_dtw_vec, get_dtw_vec_fast, dtw_upsample
from contextlib import contextmanager
from typing import List, Tuple
import logging
import torch
import sys
import os

from pedalboard import Limiter

GAIN_DB = -6
GAIN_LINEAR = 10 ** (GAIN_DB / 20.0)

CURRENT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CURRENT_PATH)
SAMOYE_PATH = os.path.join(CURRENT_PATH, "samoye")

sys.path.append(os.path.dirname(os.path.dirname(os.path.abspath(__file__))))

from samoye_processor import Processor

logger = logging.getLogger(__name__)
logger.setLevel(logging.INFO)
console_handler = logging.StreamHandler()
console_handler.setLevel(logging.INFO)
formatter = logging.Formatter('%(asctime)s - %(name)s - %(levelname)s - %(message)s')
console_handler.setFormatter(formatter)
logger.addHandler(console_handler)

    
class Pipeline:
    def __init__(self, ref_wave_path, ori_wave_path, processor:Processor):
        logger.info("create F0ReplacePipeline: ref_wave_path=%s, ori_wave_path=%s", ref_wave_path, ori_wave_path)
        self.ref_wave_path = ref_wave_path
        self.ori_wave_path = ori_wave_path
        self.modified_audio_ori = None
        self.modified_audio_ref = None
        self.f0_ref = None
        self.f0_ori = None
        self.whisper_ref = None
        self.whisper_ori = None
        self.hubert_ref = None
        self.hubert_ori = None
        self.mix_feature_ref = None
        self.mix_feature_ori = None
        self.contacted_vec_ref = None
        self.contacted_vec_ori = None
        self.lufs_available = None
        self.processor = processor
        self.sample_rate = processor.samoye_config.data.sampling_rate
        self.vecmatch_debug_probe = []
        self.vecmatch_debug_probe_result = None
        
    def get_audio_ref(self):
        if self.modified_audio_ref is None:
            # logger.info("load ref audio")
            self.modified_audio_ref, rate = librosa.load(self.ref_wave_path, sr=self.sample_rate, mono=True)
            
            meter = pyln.Meter(rate)  # ITU-R BS.1770
            # 先归一化到-15 LUFS
            loudness = meter.integrated_loudness(self.modified_audio_ref)
            self.modified_audio_ref = pyln.normalize.loudness(self.modified_audio_ref, loudness, -15.0)
        # else:
        #     logger.info("use modified ref audio")
        return self.modified_audio_ref
    
    def get_audio_ori(self):
        if self.modified_audio_ori is None:
            # logger.info("load ori audio")
            self.modified_audio_ori, rate = librosa.load(self.ori_wave_path, sr=self.sample_rate, mono=True)

            meter = pyln.Meter(rate)  # ITU-R BS.1770
            # 先归一化到-15 LUFS
            loudness = meter.integrated_loudness(self.modified_audio_ori)
            self.modified_audio_ori = pyln.normalize.loudness(self.modified_audio_ori, loudness, -15.0)
        # else:
        #     logger.info("use modified ori audio")
        return self.modified_audio_ori
    
    @contextmanager
    def get_audio_ref_path(self):
        if self.modified_audio_ref is None:
            # logger.info("contextmanager:load ref audio")
            yield self.ref_wave_path
        else:
            # logger.info("contextmanager:load modified ref audio")
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                soundfile.write(f.name, self.get_audio_ref(), self.sample_rate)
                yield f.name

    @contextmanager
    def get_audio_ori_path(self):
        if self.modified_audio_ori is None:
            # logger.info("contextmanager:load ori audio")
            yield self.ori_wave_path
        else:
            # logger.info("contextmanager:load modified ori audio")
            with tempfile.NamedTemporaryFile(suffix=".wav") as f:
                soundfile.write(f.name, self.get_audio_ori(), self.sample_rate)
                yield f.name

    @staticmethod
    def calc_lufs_per_second(data, rate):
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
    
    @staticmethod
    def get_second_available_lufs_from_audio(data_ori, rate_ori, data_ref, rate_ref, min_lufs=-40):
        lufs_ori = Pipeline.calc_lufs_per_second(data_ori, rate_ori)
        lufs_ref = Pipeline.calc_lufs_per_second(data_ref, rate_ref)
        res = []
        for i in range(min(len(lufs_ori), len(lufs_ref))):
            if lufs_ori[i] > min_lufs and lufs_ref[i] > min_lufs:
                res.append(True)
            else:
                res.append(False)
        return res
    
    def get_second_available_lufs(self, min_lufs=-40):
        ori = self.get_audio_ori()
        ref = self.get_audio_ref()
        return self.get_second_available_lufs_from_audio(
            ori,
            self.sample_rate, 
            ref, 
            self.sample_rate, 
            min_lufs=min_lufs)


    @staticmethod
    def get_items_in_range(data, start, end):
        left = bisect.bisect_left(data, start)
        right = bisect.bisect_right(data, end)

        for x in data[left:right]:
            yield x

    @staticmethod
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
    
    @staticmethod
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
    
    @staticmethod
    def load_f0_file_pair(f0_path):
        f0 = []
        with open(f0_path, "r", encoding="utf-8") as f:
            f0_lines = f.readlines()
            for line in f0_lines:
                line_arr = line.strip().split(",")
                f0.append((line_arr[0], int(line_arr[1])))
        return f0
    
    @staticmethod
    def save_f0_pair(f0, f0_path):
        with open(f0_path, "w", encoding="utf-8") as f:
            for item in f0:
                f.write(f"{item[0]},{item[1]}\n")
    
    @contextmanager
    def get_ref_f0_path(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=True) as f:
            f0_path = f.name
            f0_data = self.get_ref_f0()
            logger.info("contextmanager:save ref f0")
            self.save_f0_pair(f0_data, f0_path)
            yield f0_path

    @contextmanager
    def get_ori_f0_path(self):
        with tempfile.NamedTemporaryFile(suffix=".txt", delete=True) as f:
            f0_path = f.name
            f0_data = self.get_ori_f0()
            logger.info("contextmanager:save ori f0")
            self.save_f0_pair(f0_data, f0_path)
            yield f0_path

    def get_ref_f0(self, force=False):
        if self.f0_ref is None or force:
            ref_wave = self.get_audio_ref()
            logger.info("compute ref f0")
            self.f0_ref = self.processor.compute_f0_with_time(ref_wave, self.sample_rate)
        return self.f0_ref

    def get_ori_f0(self, force=False):
        if self.f0_ori is None or force:
            ori_wave = self.get_audio_ori()
            logger.info("compute ori f0")
            self.f0_ori = self.processor.compute_f0_with_time(ori_wave, self.sample_rate)
        return self.f0_ori

    def get_ref_whisper(self, force=False):
        if self.whisper_ref is None or force:
            ref_wave = self.get_audio_ref()
            logger.info("compute ref whisper")
            self.whisper_ref = self.processor.compute_whisper(ref_wave, self.sample_rate)
        return self.whisper_ref

    def get_ori_whisper(self, force=False):
        if self.whisper_ori is None or force:
            ori_wave = self.get_audio_ori()
            logger.info("compute ori whisper")
            self.whisper_ori = self.processor.compute_whisper(ori_wave, self.sample_rate)
        return self.whisper_ori
        
    def get_ref_hubert(self, force=False):
        if self.hubert_ref is None or force:
            ref_wave = self.get_audio_ref()
            logger.info("compute ref hubert")
            self.hubert_ref = self.processor.compute_hubert(ref_wave, self.sample_rate)
        return self.hubert_ref

    def get_ori_hubert(self, force=False):
        if self.hubert_ori is None or force:
            logger.info("compute ori hubert")
            ori_wave = self.get_audio_ori()
            self.hubert_ori = self.processor.compute_hubert(ori_wave, self.sample_rate)
        return self.hubert_ori

    def get_ref_mix_vec(self):
        if self.mix_feature_ref is None:
            logger.info("compute ref mix feature")
            self.mix_feature_ref = self.get_mix_time_feature(self.get_ref_whisper(), self.get_ref_hubert())
        return self.mix_feature_ref

    def get_ori_mix_vec(self):
        if self.mix_feature_ori is None:
            logger.info("compute ori mix feature")
            self.mix_feature_ori = self.get_mix_time_feature(self.get_ori_whisper(), self.get_ori_hubert())
        return self.mix_feature_ori

    def get_ori_contact_vec(self):
        if self.contacted_vec_ori is None:
            logger.info("compute ori contacted vec")
            self.contacted_vec_ori = np.concat([self.get_ori_whisper(), self.get_ori_hubert()], axis=1)
        return self.contacted_vec_ori
    
    def get_ref_contact_vec(self):
        if self.contacted_vec_ref is None:
            logger.info("compute ref contacted vec")
            self.contacted_vec_ref = np.concat([self.get_ref_whisper(), self.get_ref_hubert()], axis=1)
        return self.contacted_vec_ref

    # 执行音频片段复制
    @staticmethod
    def copy_segment(global_wav, copy_index_begin, copy_index_end, seg_shift):
        copy_source_begin = copy_index_begin
        copy_source_end = copy_index_end
        copy_target_begin = copy_index_begin + seg_shift
        copy_target_end = copy_index_end + seg_shift
        copy_seg_size = copy_source_end - copy_source_begin
        print(f"seg_shift={seg_shift} copy: ({copy_source_begin}, {copy_source_end}) -> ({copy_target_begin}, {copy_target_end})")
        
        # 采样点必须是整数索引
        src_begin = int(copy_source_begin)
        src_end   = int(copy_source_end)
        dst_begin = int(copy_target_begin)
        dst_end   = int(copy_target_end)

        length = src_end - src_begin
        if length <= 0:
            return

        # 边界保护（防止越界崩溃）
        n = len(global_wav)
        if src_begin < 0 or src_end > n or dst_begin < 0 or dst_end > n:
            print("skip: out of range")
            return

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
        
    def copy_segment_in_ref(self, copy_index_begin, copy_index_end, seg_shift):
        self.copy_segment(self.get_audio_ref(), copy_index_begin, copy_index_end, seg_shift)
        self.f0_ref = None
        self.whisper_ref = None
        self.hubert_ref = None

    def copy_segment_in_ori(self, copy_index_begin, copy_index_end, seg_shift):
        self.copy_segment(self.get_audio_ori(), copy_index_begin, copy_index_end, seg_shift)
        self.f0_ori = None
        self.whisper_ori = None
        self.hubert_ori = None
    
    # 执行f0匹配
    def match_f0(self, method="L1", available_note_ratio=0, f0_image_out_path=None, dump_peaks=False):
        logger.info("match f0 method=%s", method)

        lufs_avail = self.get_second_available_lufs()
        
        f0_ori_ori = self.get_ori_f0()
        f0_ref_ori = self.get_ref_f0()
        print("render_f0_replace: f0_ori_ori:", len(f0_ori_ori), "f0_ref_ori:", len(f0_ref_ori))
        f0_ori_avail = []
        f0_ref_avail = []
        f0_ori_with_mute = []
        f0_ref_with_mute = []
        # print(len(lufs_avail), len(f0_ori_ori), len(f0_ref_ori))
        for i in range(min(len(f0_ori_ori), len(f0_ref_ori))):
            lufs_index = i//100
            if f0_ori_ori[i][1] > 0 and f0_ref_ori[i][1] > 0 and lufs_index < len(lufs_avail) and lufs_avail[lufs_index]:
                f0_ori_value = math.log(f0_ori_ori[i][1])/math.log(2)
                f0_ref_value = math.log(f0_ref_ori[i][1])/math.log(2)
                f0_ori_avail.append(f0_ori_value)
                f0_ref_avail.append(f0_ref_value)
                f0_ori_with_mute.append(f0_ori_value)
                f0_ref_with_mute.append(f0_ref_value)
            else:
                f0_ori_with_mute.append(0)
                f0_ref_with_mute.append(0)

                
        if available_note_ratio > 0:
            print("render_f0_replace: available_note_ratio =", available_note_ratio)
            # 只取前 available_note_ratio 的音符
            f0_ori_avail = f0_ori_avail[:int(len(f0_ref_avail) * available_note_ratio)]
            f0_ref_avail = f0_ref_avail[:int(len(f0_ref_avail) * available_note_ratio)]

        print("render_f0_replace: available f0 count:", len(f0_ori_avail))
        
        if method == "L1":
            print("render_f0_replace: use_L1_optimize")
            # 尝试多个八度偏移，选择L1距离最小的那个
            f0_delta = best_shift(f0_ori_avail, f0_ref_avail) #执行L1优化
        else:
            if method == "mean":
                f0_ref = np.mean(f0_ref_avail)
                f0_ori = np.mean(f0_ori_avail)
            elif method == "median":
                f0_ref = np.median(f0_ref_avail)
                f0_ori = np.median(f0_ori_avail)
            elif method == "kmeans":
                # 将音频的 MIDI 音高（midi_pitches）进行 K-Means 聚类（n_clusters=2）。
                # 对聚类中心进行排序，取较小的中心点（centers_sorted[0]）作为主歌/稳定段落的参考音高。
                f0_ref = self.kmeans_pitch(f0_ref_avail)
                f0_wav = self.kmeans_pitch(f0_ori_avail)
            else:
                raise Exception("Unknown method: " + method)
            f0_delta = math.log(f0_wav / f0_ref)/math.log(2)

        if f0_image_out_path is not None:
            # drawing_f0_ori = f0_ori_avail
            # drawing_f0_ref = f0_ref_avail
            drawing_f0_ori = f0_ori_with_mute
            drawing_f0_ref = f0_ref_with_mute
            if dump_peaks:
                peaks_ori, props_wav = find_peaks(
                    np.array(drawing_f0_ori),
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
                # print("Found peaks in f0_ori_avail at indices:", peaks_ori)
                # print("Found peaks in f0_ref_avail at indices:", peaks_ref)

            plt.figure(figsize=(80, 6))
            ax = plt.gca()
            ax.xaxis.set_major_locator(MultipleLocator(10))
            ax.xaxis.set_minor_locator(MultipleLocator(1))
            plt.plot(np.arange(len(drawing_f0_ori)) * 0.01, drawing_f0_ori, label='f0_ori_avail')
            plt.plot(np.arange(len(drawing_f0_ref)) * 0.01, drawing_f0_ref, label='f0_ref_avail')

            if dump_peaks:
                # 标出 wav 的峰
                plt.scatter(
                    peaks_ori * 0.01,
                    np.array(drawing_f0_ori)[peaks_ori],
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

        return f0_delta

    def apply_f0_delta_to_ori(self, f0_delta):
        logger.info("apply f0_delta to ori, f0_delta=%s", f0_delta)
        f0_ori_ori = self.get_ori_f0()
        for i in range(len(f0_ori_ori)):
            f0_ori_ori[i] = (f0_ori_ori[i][0], round(f0_ori_ori[i][1] * (2 ** f0_delta)))

    def apply_f0_delta_to_ref(self, f0_delta):
        logger.info("apply f0_delta to ref, f0_delta=%s", f0_delta)
        f0_ref_ori = self.get_ref_f0()
        for i in range(len(f0_ref_ori)):
            f0_ref_ori[i] = (f0_ref_ori[i][0], round(f0_ref_ori[i][1] * (2 ** f0_delta)))

    # 对ori执行整体移动
    def time_shift(self, use_seg_shift=True):
        logger.info("processing time shift, use_seg_shift=%s", use_seg_shift)
        lufs_avail = self.get_second_available_lufs()
        f0_wav_ori = self.get_ori_f0()
        f0_ref_ori = self.get_ref_f0()
        f0_wav_avail = []
        f0_ref_avail = []
        for i in range(min(len(f0_wav_ori), len(f0_ref_ori))):
                lufs_index = i//100
                if f0_wav_ori[i][1] > 0 and f0_ref_ori[i][1] > 0 and lufs_index < len(lufs_avail) and lufs_avail[lufs_index]:
                    f0_wav_avail.append(math.log(f0_wav_ori[i][1])/math.log(2))
                    f0_ref_avail.append(math.log(f0_ref_ori[i][1])/math.log(2))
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
        logger.info("Calculated optimal time shift (seconds):%s", time_shift_global)

        wav = self.get_audio_ori()
        sr = self.sample_rate
        time_shift_samples = int(time_shift_global * sr)
        if time_shift_samples > 0:
            wav = np.concatenate((np.zeros(time_shift_samples), wav))
        elif time_shift_samples < 0:
            wav = np.concatenate((wav[-time_shift_samples:], np.zeros(-time_shift_samples)))
        self.modified_audio_ori = wav

        if use_seg_shift:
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
                for seg_peak_ref in self.get_items_in_range(peaks_ref_second, loud_status[i][0], loud_status[i][1]):
                    seg_peaks_ref.append(seg_peak_ref*sr)
                for seg_peak_wav in self.get_items_in_range(peaks_wav_second, loud_status[i][0], loud_status[i][1]):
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
                
                self.copy_segment_in_ori(loud_status[i][0]*sr, loud_status[i][1]*sr, seg_shift)
        self.f0_ori = None
        self.whisper_ori = None
        self.hubert_ori = None
    
    def do_vec_match_with_sentences(self, sentences: list, use_vector="hubert", max_do_f0_match_avg_cost=1):
        sentences_sec = []
        for sentence in sentences:
            if isinstance(sentence, list) or isinstance(sentence, tuple):
                begin_sec = sentence[0]
                end_sec = sentence[1]
                if isinstance(begin_sec, (int, float)) and isinstance(end_sec, (int, float)):
                    sentences_sec.append([begin_sec, end_sec])
        
        result = []

        #扩展边界
        for i in range(len(sentences_sec)-1):
            current_end = sentences_sec[i][1]
            next_begin = sentences_sec[i+1][0]
            gap = next_begin - current_end
            if gap < 1.0: #如果间隔小于1秒，就扩展边界到两者中点
                mid_point = (current_end + next_begin) / 2
                sentences_sec[i][1] = mid_point
                sentences_sec[i+1][0] = mid_point
            else:
                sentences_sec[i][1] += 0.5
                sentences_sec[i+1][0] -= 0.5

        
        #处理首尾
        n = len(sentences_sec)
        if n > 0:
            if sentences_sec[0][0] > 0.5:
                sentences_sec[0][0] -= 0.5
            sentences_sec[n - 1][1] += 0.5

        #开始匹配
        for sentence in sentences_sec:
            result.append(self.seg_vec_match(
                sentence[0],
                sentence[1],
                use_vector=use_vector,
                max_do_f0_match_avg_cost=max_do_f0_match_avg_cost))
        return result

    def seg_vec_match(self, begin: float, end: float, use_vector="hubert",
                  max_do_f0_match_avg_cost=1, extend=4):
        # -------- 选择特征 --------
        if use_vector == "hubert":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_hubert()
            vec_ref = self.get_ref_hubert()

        elif use_vector == "whisper":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_whisper()
            vec_ref = self.get_ref_whisper()

        elif use_vector == "mix":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_mix_vec()
            vec_ref = self.get_ref_mix_vec()

        elif use_vector == "contact":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_contact_vec()
            vec_ref = self.get_ref_contact_vec()

        else:
            raise ValueError("unknown vector type")

        # -------- 原始区间 --------
        begin_index = round(begin / frame_hop_sec)
        end_index = round(end / frame_hop_sec)

        # -------- 扩展区间 --------
        extend_frames = round(extend / frame_hop_sec)

        ext_begin = max(0, begin_index - extend_frames)
        ext_end = min(len(vec_ori), end_index + extend_frames)

        if ext_end <= ext_begin:
            return {
                "begin": begin,
                "end": end,
                "process_size": 0,
                "avg_cost": -1,
                "status": "skip due to empty extended segment"
            }

        # -------- 切片（扩展后的）--------
        vec_ori_ext = vec_ori[ext_begin:ext_end]
        vec_ref_ext = vec_ref[ext_begin:ext_end]

        ori_seg_len = len(vec_ori_ext)
        ref_seg_len = len(vec_ref_ext)

        if ori_seg_len == 0 or ref_seg_len == 0:
            return {
                "begin": begin,
                "end": end,
                "process_size": 0,
                "avg_cost": -1,
                "status": "skip due to empty segment"
            }

        if ori_seg_len != ref_seg_len:
            min_len = min(ori_seg_len, ref_seg_len)
            vec_ori_ext = vec_ori_ext[:min_len]
            vec_ref_ext = vec_ref_ext[:min_len]

        # -------- DTW --------
        f0_map, avg_cost = get_dtw_vec(vec_ori_ext, vec_ref_ext, return_avg_cost=True)
        # f0_map, avg_cost = get_dtw_vec_fast(vec_ori_ext, vec_ref_ext, return_avg_cost=True)

        if avg_cost > max_do_f0_match_avg_cost:
            return {
                "begin": begin,
                "end": end,
                "process_size": 0,
                "avg_cost": avg_cost,
                "status": "skip due to high avg_cost"
            }

        ref_f0 = self.get_ref_f0()

        # -------- 映射基准（注意：现在是 ext_begin）--------
        base = ext_begin * 2

        # -------- 原始区间在扩展区间中的偏移 --------
        write_begin = begin_index - ext_begin
        write_end = write_begin + (end_index - begin_index)

        # -------- step1: 缓存 --------
        src_f0 = [None] * len(f0_map)

        for i in range(len(f0_map)):
            mapping_value = f0_map[i] + base
            if 0 <= mapping_value < len(ref_f0):
                src_f0[i] = ref_f0[mapping_value][1]

        # -------- step2: 只写回原始区间 --------
        for i in range(write_begin, write_end):

            if i < 0 or i >= len(src_f0):
                continue

            global_i = base + i

            if global_i >= len(ref_f0):
                break

            new_f0 = src_f0[i]
            if new_f0 is None:
                continue

            t, _ = ref_f0[global_i]
            ref_f0[global_i] = (t, new_f0)

        return {
            "begin": begin,
            "end": end,
            "process_size": (end_index - begin_index) * frame_hop_sec,
            "avg_cost": avg_cost,
            "write_begin": (write_begin+ext_begin) * frame_hop_sec,
            "write_end": (write_end+ext_begin) * frame_hop_sec,
            "ext_begin": ext_begin * frame_hop_sec,
            "ext_end": ext_end * frame_hop_sec,
            "status": "success"
        }

    def full_vec_match(self, use_vector="hubert", sentences=None): #可选用hubert还是whisper
        logger.info("do vec_match:use_vector=%s", use_vector)
        
        if use_vector == "hubert":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_hubert()
            vec_ref = self.get_ref_hubert()

        elif use_vector == "whisper":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_whisper()
            vec_ref = self.get_ref_whisper()

        elif use_vector == "mix":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_mix_vec()
            vec_ref = self.get_ref_mix_vec()

        elif use_vector == "contact":
            frame_hop_sec = 0.02
            vec_ori = self.get_ori_contact_vec()
            vec_ref = self.get_ref_contact_vec()

        else:
            raise ValueError("unknown vector type")
        
        # 统一向量长度
        min_len = min(len(vec_ori), len(vec_ref))
        vec_ori = vec_ori[:min_len]
        vec_ref = vec_ref[:min_len]

        # 扩展sentences
        if sentences is not None:
            sentences_sec = []
            for sentence in sentences:
                if isinstance(sentence, list) or isinstance(sentence, tuple):
                    begin_sec = sentence[0]
                    end_sec = sentence[1]
                    if isinstance(begin_sec, (int, float)) and isinstance(end_sec, (int, float)):
                        sentences_sec.append([begin_sec, end_sec])

            #扩展边界
            for i in range(len(sentences_sec)-1):
                current_end = sentences_sec[i][1]
                next_begin = sentences_sec[i+1][0]
                gap = next_begin - current_end
                if gap < 1.0: #如果间隔小于1秒，就扩展边界到两者中点
                    mid_point = (current_end + next_begin) / 2
                    sentences_sec[i][1] = mid_point
                    sentences_sec[i+1][0] = mid_point
                else:
                    sentences_sec[i][1] += 0.5
                    sentences_sec[i+1][0] -= 0.5
            
            #处理首尾
            n = len(sentences_sec)
            if n > 0:
                if sentences_sec[0][0] > 0.5:
                    sentences_sec[0][0] -= 0.5
                sentences_sec[n - 1][1] += 0.5

            # 继续扩展直到遇到静音或者另一个区间，保证覆盖整个句子
            win_sec = 0.2
            silence_threshold = -40

            vol = compute_window_volume(self.get_audio_ori(), self.sample_rate, win_sec)

            n = len(vol)

            is_voice = vol > silence_threshold


            for i in range(len(sentences_sec)):

                begin_sec, end_sec = sentences_sec[i]

                # 转为索引
                begin_idx = int(begin_sec / win_sec)
                end_idx = int(end_sec / win_sec)

                # =========================
                # 关键：边界裁剪
                # =========================
                begin_idx = max(0, min(begin_idx, n - 1))
                end_idx   = max(0, min(end_idx, n - 1))

                # ---------- 左边界 ----------
                if i == 0:
                    left_limit = 0
                else:
                    left_limit = int(sentences_sec[i-1][1] / win_sec)
                    left_limit = max(0, min(left_limit, n - 1))

                # 向左扩展
                while begin_idx > left_limit:
                    if begin_idx - 1 < 0:
                        break
                    if not is_voice[begin_idx - 1]:
                        break
                    begin_idx -= 1


                # ---------- 右边界 ----------
                if i == len(sentences_sec) - 1:
                    right_limit = n - 1
                else:
                    right_limit = int(sentences_sec[i+1][0] / win_sec)
                    right_limit = max(0, min(right_limit, n - 1))

                # 向右扩展
                while end_idx < right_limit:
                    if end_idx >= n:
                        break
                    if not is_voice[end_idx]:
                        break
                    end_idx += 1

                # 写回时间
                sentences_sec[i][0] = begin_idx * win_sec
                sentences_sec[i][1] = end_idx * win_sec
            
            sentences = sentences_sec

        vecmatch_debug_probe = []
        if isinstance(self.vecmatch_debug_probe, list):
            for time_area in self.vecmatch_debug_probe:
                if isinstance(time_area, list) or isinstance(time_area, tuple):
                    begin_sec = time_area[0]
                    end_sec = time_area[1]
                    vecmatch_debug_probe.append([float(begin_sec), float(end_sec)])

        f0_map, avg_cost, segment_costs, self.vecmatch_debug_probe_result = get_dtw_vec_fast(
            vec_ori,
            vec_ref,
            return_avg_cost=True,
            segments=sentences,
            debug_probe=vecmatch_debug_probe
        )
        f0_map = dtw_upsample(f0_map)
        ref_f0 = self.get_ref_f0()
        tmp_f0 = [(item[0], item[1]) for item in ref_f0]
        for i in range(len(tmp_f0)):
            if i<len(f0_map):
                mapping_value = f0_map[i]
                if mapping_value >= 0 and mapping_value < len(tmp_f0):
                    # print(tmp_f0[i], ref_f0[mapping_value])
                    tmp_f0[i] = (tmp_f0[i][0], ref_f0[mapping_value][1])
        logger.info("f0_ref update")
        self.f0_ref = tmp_f0 # f0_ref是真正参与计算的f0

        if sentences is None:
            result_seg_status = None
        else:
            result_seg_status = []
            if segment_costs is not None and len(segment_costs) > 0:
                for i in range(len(sentences)):
                    result_seg_status.append({
                        "begin": sentences[i][0],
                        "end": sentences[i][1],
                        "process_size": sentences[i][1] - sentences[i][0],
                        "avg_cost": segment_costs[i],
                        "status": "success" if segment_costs[i] > 0 else "skip due to empty segment"
                    })

        return avg_cost, result_seg_status

    @torch.inference_mode
    def get_mix_time_feature(self, whisper:np.ndarray, hubert:np.ndarray):
        x = self.processor.samoye_model.enc_p.pre(
            torch.transpose(torch.from_numpy(whisper).float().to(self.processor.device).unsqueeze(0), 1, -1))
        x += self.processor.samoye_model.enc_p.hub(
            torch.transpose(torch.from_numpy(hubert).float().to(self.processor.device).unsqueeze(0), 1, -1))
        x = x.squeeze(0).transpose(0, 1)
        return x.cpu().detach().numpy()

    @staticmethod
    def _find_zero_crossing(x: np.ndarray, idx: int, direction: int, max_search: int):
        """
        在 idx 附近寻找零交叉
        direction:
            1  向右
        -1  向左
        """
        n = len(x)
        i = idx

        for _ in range(max_search):
            j = i + direction
            if j <= 0 or j >= n:
                break

            if x[i] * x[j] <= 0:
                return j

            i = j

        return idx

    @staticmethod
    def copy_segment_inplace(
        src: np.ndarray,
        dst: np.ndarray,
        sr: int,
        begin: float,
        end: float,
        max_search: int = 2048,
    ):
        """
        将 src 的一段复制到 dst，对 dst 原地修改

        返回:
            new_begin_sec
            new_end_sec
        """

        n_src = len(src)
        n_dst = len(dst)

        b = int(begin)
        e = int(end)

        b = max(1, min(b, n_src - 2))
        e = max(1, min(e, n_src - 2))

        # ---------- 源音频零交叉 ----------
        b_new = Pipeline._find_zero_crossing(src, b, -1, max_search)
        e_new = Pipeline._find_zero_crossing(src, e, 1, max_search)

        seg_len = e_new - b_new

        if seg_len <= 0:
            return begin, end

        # ---------- dst 边界检查 ----------
        if e_new > n_dst:
            seg_len = n_dst - b_new
            e_new = b_new + seg_len

        # ---------- 起点 click 处理 ----------
        zb = Pipeline._find_zero_crossing(dst, b_new, 1, max_search)
        if zb > b_new:
            dst[b_new:zb] = 0.0

        # ---------- 终点 click 处理 ----------
        ze = Pipeline._find_zero_crossing(dst, e_new, 1, max_search)
        if ze > e_new:
            dst[e_new:ze] = 0.0

        # ---------- 覆盖复制 ----------
        dst[b_new:e_new] = src[b_new:e_new]

        return b_new / sr, e_new / sr

    @staticmethod
    def complement_segments(segments, t):
        """
        计算 [0, t] 与给定区间集合的补集
        
        segments: [{"begin": float, "end": float}, ...]
        t: float
        
        return: [{"begin": float, "end": float}, ...]
        """

        # 1. 裁剪到 [0, t]
        clipped = []
        for seg in segments:
            b = max(0, seg["begin"])
            e = min(t, seg["end"])
            if e > b:
                clipped.append((b, e))

        if not clipped:
            return [{"begin": 0, "end": t}] if t > 0 else []

        # 2. 按 begin 排序
        clipped.sort()

        # 3. 合并重叠区间
        merged = []
        cur_b, cur_e = clipped[0]

        for b, e in clipped[1:]:
            if b <= cur_e:
                cur_e = max(cur_e, e)
            else:
                merged.append((cur_b, cur_e))
                cur_b, cur_e = b, e

        merged.append((cur_b, cur_e))

        # 4. 求补集
        result = []
        prev = 0

        for b, e in merged:
            if b > prev:
                result.append({"begin": prev, "end": b})
            prev = e

        if prev < t:
            result.append({"begin": prev, "end": t})

        return result

    def render(
            self,
            output_path, 
            spk_wave_path=None ,
            shift=0, 
            out_f0_image=None, 
            sentences=None,
            max_do_render_avg_cost=1,
            detection_pitch_shift=0,
            check_f0=False):
        assert isinstance(output_path, str)
        assert isinstance(shift, int)
        logger.info("rendering:output_path=%s", output_path)
        return self.render_multi_shift(
            [(output_path, shift)], 
            spk_wave_path, 
            out_f0_image, 
            sentences, 
            max_do_render_avg_cost, 
            detection_pitch_shift,
            check_f0=check_f0)
    
    def render_multi_shift(self, output:List[Tuple[str, int]], 
                           spk_wave_path=None, 
                           out_f0_image=None,
                           sentences=None, # 只处理这些句子，格式同do_vec_match_with_sentences的返回值
                           max_do_render_avg_cost=1,
                           detection_pitch_shift=0,
                           check_f0=False):
        result = {}
        if sentences is not None:
            # sentenses_index = [{"begin": item["begin"]*self.sample_rate, "end": item["end"]*self.sample_rate} for item in sentences if item["avg_cost"] <= max_do_render_avg_cost]
            sentenses_index = []
            sentenses_skiped = []
            for item in sentences:
                if item["avg_cost"] > 0 and item["avg_cost"] <= max_do_render_avg_cost:
                    sentenses_index.append({"begin": item["begin"]*self.sample_rate, "end": item["end"]*self.sample_rate})
                else:
                    sentenses_skiped.append(item)
            complement_segments = self.complement_segments(sentenses_index, self.get_audio_ori().shape[0])
            result["keep_ori"] = [{"begin": item["begin"]/self.sample_rate, "end": item["end"]/self.sample_rate} for item in complement_segments]
            result["sentenses_skiped"] = sentenses_skiped
        

        with self.get_audio_ori_path() as ori_audio:
            target_f0 = self.get_ref_f0()
            f0_tmp = [item[1] for item in target_f0]
            self.f0_max = max(f0_tmp)
            self.f0_min = min(f0_tmp)
            self.f0_mean = statistics.mean(f0_tmp)
            self.f0_std = statistics.stdev(f0_tmp)
            self.f0_median = statistics.median(f0_tmp)

            spk = self.processor.samoye_model.spk_encoder_helper.forward([spk_wave_path if spk_wave_path else ori_audio], infer=True)
            spk = spk.to(self.processor.device)

            if out_f0_image is not None:
                plt.figure(figsize=(80, 6))

                ori_f0 = self.get_ori_f0()
                ref_f0 = self.get_ref_f0()

                plt.plot([item[1] for item in ori_f0], label="ori")
                plt.plot([item[1] for item in ref_f0], label="ref")
            
            lufs_avail = self.get_second_available_lufs()
            res_map = dict()

            f0_delta = 0

            if check_f0:
                # 测试是否出现了倍频的情况
                res_init = self.processor.generate_batch(
                    self.get_ori_whisper(),
                    target_f0,
                    self.get_ori_hubert(),
                    [0, -12],
                    spk
                )
                res_map[0] = res_init[0]
                res_map[-12] = res_init[1]

                f0_ori = self.get_ori_f0()
                f0_audio_shift_0 = self.processor.compute_f0_with_time(res_map[0], self.processor.samoye_config.data.sampling_rate)
                f0_audio_shift_12 = self.processor.compute_f0_with_time(res_map[-12], self.processor.samoye_config.data.sampling_rate)

                L1_distance_shift_0 = 0
                L1_distance_shift_12 = 0

                for i in range(min(len(f0_ori), len(f0_audio_shift_0), len(f0_audio_shift_12))):
                    lufs_index = i//100
                    if lufs_index < len(lufs_avail) and lufs_avail[lufs_index]:
                        if f0_ori[i][1] > 0 and f0_audio_shift_0[i][1] > 0 and f0_audio_shift_12[i][1] > 0:
                            f0_ori_value = math.log(f0_ori[i][1])/math.log(2)
                            f0_audio_shift_0_value = math.log(f0_audio_shift_0[i][1])/math.log(2)
                            f0_audio_shift_12_value = math.log(f0_audio_shift_12[i][1])/math.log(2)
                            L1_distance_shift_0 += abs(f0_ori_value - f0_audio_shift_0_value)
                            L1_distance_shift_12 += abs(f0_ori_value - f0_audio_shift_12_value)
                
                if L1_distance_shift_0 > L1_distance_shift_12:
                    f0_delta = -12
                else:
                    f0_delta = 0
                logger.info("f0_delta=%d L1_distance_shift_0=%f L1_distance_shift_12=%f", f0_delta, L1_distance_shift_0, L1_distance_shift_12)

            render_out_status = []
            ori_audio_shifted = self.get_audio_ori()
            # 对音频执行变调
            # ori_audio_shifted = librosa.effects.pitch_shift(ori_audio_shifted, self.sample_rate, detection_pitch_shift*12)
            
            for item in output:
                render_out_status_current = {}
                if sentences is not None:
                    render_out_status_current["override_segments"] = []
                current_shift = item[1] + f0_delta
                if current_shift in res_map:
                    res = res_map[current_shift]
                else:
                    res = self.processor.generate_batch(
                        self.get_ori_whisper(),
                        target_f0,
                        self.get_ori_hubert(),
                        [current_shift],
                        spk
                    )[0]
                if sentences is not None:
                    for seg in complement_segments:
                        b_new, e_new = self.copy_segment_inplace(ori_audio_shifted, res, self.sample_rate, seg["begin"], seg["end"])
                        render_out_status_current["override_segments"].append({"begin": b_new, "end": e_new})
                
                res = loudness_match_ola_lufs(res, self.get_audio_ori(), self.sample_rate)
                
                meter = pyln.Meter(self.sample_rate)
                loudness = meter.integrated_loudness(res)
                # 归一化到 -14 LUFS
                res = pyln.normalize.loudness(res, loudness, -14.0)

                # 降低 6 dB + 限制器 + 裁剪
                res = Limiter(threshold_db=-1.0)(
                    res * GAIN_LINEAR, self.sample_rate
                )
                res = np.clip(res, -1.0, 1.0)

                if out_f0_image is not None:
                    out_f0 = self.processor.compute_f0_with_time(res, self.processor.samoye_config.data.sampling_rate)
                    plt.plot([it[1] for it in out_f0], label="out_"+str(item[1]))
                soundfile.write(
                    file=item[0],
                    samplerate=self.processor.samoye_config.data.sampling_rate,
                    data=res,
                )
                render_out_status.append(render_out_status_current)
            
            result["render_out_status"] = render_out_status
            
            if out_f0_image is not None:
                plt.legend()
                plt.xlabel('index')
                plt.ylabel('value')
                plt.title('Array Comparison')
                plt.savefig(out_f0_image)
                plt.close()
            
            return result

    
    def process_simple_samoye(ori_wave_path, spk_wave_path, ref_wave_path, shift=0):
        do_samoye(
            ori_wave_path,
            spk_wave_path,
            ref_wave_path,
            shift=shift)
    
def render(
        ref_wave_path,
        wav_wave_path,
        out_wave_path,
        f0_compare="L1",
        available_note_ratio=0.8,
        shift=0,
        time_shift="auto",
        spk_wave_path=None,
        dtw_match="whisper",
        sentences=None
    ):
    logger.info("call F0ReplacePipeline")
    detection_pitch_shift = 0
    dtw_results = None

    processor = Processor()
    pipeline = Pipeline(
        ref_wave_path=ref_wave_path,
        ori_wave_path=wav_wave_path,
        processor=processor,)
    if time_shift is not None:
        pipeline.time_shift(time_shift=="seg")
    if dtw_match is not None:
        avg_cost, dtw_results = pipeline.full_vec_match(dtw_match, sentences=sentences)
    if f0_compare is not None:
        detection_pitch_shift = pipeline.match_f0(method=f0_compare, available_note_ratio=available_note_ratio)
        logger.info("detected pitch_shift=%s", detection_pitch_shift)
        pipeline.apply_f0_delta_to_ref(detection_pitch_shift)
    result = pipeline.render(output_path=out_wave_path, spk_wave_path=spk_wave_path, shift=shift, sentences=dtw_results)
    print("avg_cost:", avg_cost)
    print("dtw_results:", dtw_results)
    print("result:", result)
    return detection_pitch_shift

if __name__== "__main__":
    render(
        ref_wave_path="../outputs/52首diffpitch修音高歌曲音频/444234年轮815分/444234年轮815分-原唱干声.wav",
        wav_wave_path="../outputs/audio_test_20260130/444234年轮815分/用户演唱干声.wav",
        out_wave_path="test.mp3",
        f0_compare="L1",
        available_note_ratio=0.8,
        shift=0,
        time_shift="seg",
        spk_wave_path=None,
        dtw_match="whisper",
        sentences=[
            [15.96, 18.36], 
            [19.9, 21.98], 
            [23.76, 27.92], 
            [29.68, 31.43], 
            [31.72, 35.16], 
            [35.62, 38.82], 
            [38.82, 39.08], 
            [39.6, 43.37], 
            [43.37, 44.7], 
            [45.48, 49.01], 
            [49.84, 54.01], 
            [54.74, 58.01], 
            [58.7, 62.41], 
            [62.86, 65.4]
        ]
    )