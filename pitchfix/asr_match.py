import asyncio
import pyloudnorm as pyln
import numpy as np
import librosa
import tempfile
import math
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
from utils import get_pitch, do_samoye, audio_sync_normalize, best_shift
import matplotlib.pyplot as plt
from predict_client import main_client
from f0_match import match_words
from f0_replace import render_f0_replace
from psola import psola_time_stretch
from typing import List

def calculate_stretch_factors(points):
    #[(wav,ref),...]
    if not points:
        return []
    
    result = []
    # 处理从0到第一个点的片段
    first_a = points[0][0]
    first_b = points[0][1]
    if len(points) > 1:
        next_b = points[1][1]
    else:
        # 如果没有下一个点，无法计算持续时长，此处返回空列表或抛出异常
        return []
    
    duration_a = first_a - 0
    duration_b = next_b - first_b
    stretch_factor = duration_b / duration_a if duration_a != 0 else 0
    result.append((0, stretch_factor))
    
    # 处理每个相邻点对
    for i in range(len(points) - 1):
        current_a = points[i][0]
        next_a = points[i+1][0]
        current_b = points[i][1]
        next_b = points[i+1][1]
        duration_a = next_a - current_a
        duration_b = next_b - current_b
        stretch_factor = duration_b / duration_a if duration_a != 0 else 0
        result.append((current_a, stretch_factor))
    
    return result

def stretch_audio(wav, sr, audio_time_map):
    stretch_list = calculate_stretch_factors(audio_time_map)
    return psola_time_stretch(wav, sr, stretch_list)

def process_audio_with_time_map(
        ref_wave_path,
        wav_wave_path,
        out_wave_path,
        time_map: List[tuple],
        stretch_file="ref", # 哪个音频被拉伸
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
        f0_shift_out_path=None,
        f0_image_out_path=None,
        use_dtw_match=False,
    ):
    # 生成对齐后的音频临时文件
    with tempfile.NamedTemporaryFile(suffix=".wav", delete=True) as stretch_path_temp:
        if stretch_file == "ref":
            audio_data, sr = librosa.load(ref_wave_path, sr=None)
            stretch_audio_data = stretch_audio(audio_data, sr=sr, audio_time_map=[(item[1], item[0]) for item in time_map])
            librosa.output.write_wav(
                stretch_path_temp.name,
                stretch_audio_data,
                sr=sr
            )
            ref_to_use = stretch_path_temp.name
            wav_to_use = wav_wave_path
        else:
            audio_data, sr = librosa.load(wav_wave_path, sr=None)
            stretch_audio_data = stretch_audio(audio_data, sr=sr, audio_time_map=time_map)
            librosa.output.write_wav(
                stretch_path_temp.name,
                stretch_audio_data,
                sr=sr
            )
            ref_to_use = ref_wave_path
            wav_to_use = stretch_path_temp.name
        # 执行samoye处理
        render_f0_replace(
            ref_wave_path=ref_to_use,
            wav_wave_path=wav_to_use,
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
            spk_wave_path=wav_wave_path,
            f0_shift_out_path=f0_shift_out_path,
            f0_image_out_path=f0_image_out_path,
            use_dtw_match=use_dtw_match
        )


def get_audio_lrc(music_id, wave_path_ori):
    # 利用 main_client websocket的特性同时获取音频和歌词对齐结果
    client = main_client()
    client.ip = "192.168.111.15"
    client.port = 6093

    arg = {
        "func": ["Lyric_timstamp_analysis", "get_user_lyric_timestamp"],
        "args": {
                "cli_record_path": wave_path_ori,
                "music_id": music_id,

        }
    }
    result = asyncio.run(client.run(arg))
    return result

def process_audio_with_songid(
        ref_wave_path,
        wav_wave_path,
        out_wave_path,
        songid,
        stretch_file="ref", # 哪个音频被拉伸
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
        f0_shift_out_path=None,
        f0_image_out_path=None,
        use_dtw_match=False,
    ):
    # 根据 songid 获取 time_map
    # 请求服务器
    time_map = get_audio_lrc(songid, wav_wave_path) # 获取 time_map 的逻辑需要实现
    process_audio_with_time_map(
        ref_wave_path=ref_wave_path,
        wav_wave_path=wav_wave_path,
        out_wave_path=out_wave_path,
        time_map=time_map,
        stretch_file=stretch_file,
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
        f0_shift_out_path=f0_shift_out_path,
        f0_image_out_path=f0_image_out_path,
        use_dtw_match=use_dtw_match
    )
    
if __name__ == "__main__":
    print(calculate_stretch_factors([(1,2),(3,5),(6,9)]))