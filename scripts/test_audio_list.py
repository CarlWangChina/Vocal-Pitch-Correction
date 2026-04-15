import requests
import json
import os
import sys
import json
import csv
import numpy as np
import re as regular
import ast
import traceback

SERVER_URL = "http://127.0.0.1:8000/render"

def parse_lyric_new(target, check=False):
    def parse_lyric_string(s):
        # 匹配中文字符、空格或方括号中的内容
        pattern = regular.compile(
            r'(\[[^]]*\]|'  # 方括号内容
            r'[\u4e00-\u9fff\u3040-\u309f\u30a0-\u30ff\uac00-\ud7af]|'  # 中日韩文字
            r'[\u0000-\u007f]|'  # 基本拉丁字母、数字和符号
            r'[^\s])'  # 其他可打印字符
        )
        matches = pattern.finditer(s)
        result = []
        for match in matches:
            item = match.group(1)
            # 如果是方括号内容，去除括号
            if item.startswith('[') and item.endswith(']'):
                item = item[1:-1]
            result.append(item)
        return result

    def special_string_coperation(s):
        s_char_candidates = [
            "#", "@", "^", "?", "!"
        ]
        for s_char in s_char_candidates:
            if s_char not in s:
                break
        assert s_char != "!"
        s = np.array([str(i) for i in s])
        starts = np.where(s == "[")[0]
        ends = np.where(s == "]")[0]
        assert len(starts) == len(ends)
        for i in range(len(starts)):
            indexs = np.where(s[starts[i] + 1:ends[i]] == "'")[0]
            for index in indexs:
                s[index + starts[i] + 1] = s_char
        return "".join(s), s_char

    if isinstance(target, str):
        try:
            with open(target, 'r') as file:
                lyrics = file.readlines()
        except:
            with open(target, 'r', encoding="gbk") as file:
                lyrics = file.readlines()
    else:
        pass
        #lyrics = get_lyric(target)
    lyrics_format = []
    exceptions = []
    for i in range(len(lyrics)):
        lyric = lyrics[i]
        if lyric.startswith("karaoke.add"):
            try:
                l = lyric[11:].replace("(", "").replace(")", '').replace("\n", "").replace(";", "").replace(
                    "：", ":")
                l, schar = special_string_coperation(l)
                l = ast.literal_eval(f'[{l}]')
                s_time, e_time, content, word_duaration = l
                s_time = s_time.split(":")
                if "." in s_time[1]:
                    s_time[1] = float(s_time[1].split(".")[0]) + float(s_time[1].split(".")[1]) / 1000
                e_time = e_time.split(":")
                if "." in e_time[1]:
                    e_time[1] = float(e_time[1].split(".")[0]) + float(e_time[1].split(".")[1]) / 1000
                s_time = np.sum([float(i) % 60 * np.power(60, j) for j, i in enumerate(s_time[::-1])])
                e_time = np.sum([float(i) % 60 * np.power(60, j) for j, i in enumerate(e_time[::-1])])
                duration = e_time - s_time
                content_standard = np.array(parse_lyric_string(content.replace(schar, "'")))
                word_duarations = word_duaration.split(",")
                assert len(word_duarations) == len(content_standard)
                word_duarations = np.array([int(i) for i in word_duaration.split(",")])
                lyric_sing_valid_2 = np.array(
                    [i not in {"女：", "男：", "合：", "伴：", "", " "} for i in content_standard])
                lyric_sing_valid_1 = np.array(word_duarations) > 0
                lyric_sing_valid = lyric_sing_valid_1 * lyric_sing_valid_2
                re = {
                    "score_point_index": i,
                    "s_time": s_time,
                    "e_time": e_time,
                    "content": content,
                    "content_standard": list(content_standard),
                    "total_duration": duration,
                    "word_duarations": list(word_duarations),
                    "lyric_sing_valid": lyric_sing_valid
                }
                if check:
                    re["raw_lyric"] = lyric
                lyrics_format.append(re)
            except Exception as e:
                if check:
                    exceptions.append({"index": i, "lyric": lyric, "issue": str(traceback.format_exc())})
                else:
                    raise Exception(str(i) + "_" + lyric + "_" + str(e))
    if check:
        return lyrics_format, exceptions
    else:
        return lyrics_format
    
def convert_numpy(obj):
    if isinstance(obj, dict):
        return {k: convert_numpy(v) for k, v in obj.items()}
    elif isinstance(obj, list):
        return [convert_numpy(i) for i in obj]
    elif isinstance(obj, tuple):
        return tuple(convert_numpy(i) for i in obj)
    elif isinstance(obj, np.integer):
        return int(obj)
    elif isinstance(obj, np.floating):
        return float(obj)
    elif isinstance(obj, np.bool_):
        return bool(obj)
    elif isinstance(obj, np.ndarray):
        return obj.tolist()
    else:
        return obj

def parse_lyric(music_id):
    ksc_path = "/data/nfs/fine_align_lyrics/{}/{}/{}.ksc".format(
        str(music_id)[:2], str(music_id)[2:4], str(music_id)
    )
    lyric = parse_lyric_new(ksc_path)[1:]
    return lyric

def time_to_seconds(time_str):
    # 分割分钟、秒和毫秒部分
    parts = time_str.split(':')
    minutes = int(parts[0])
    seconds_part = parts[1].split('.')
    seconds = int(seconds_part[0])
    milliseconds = int(seconds_part[1]) if len(seconds_part) > 1 else 0
    
    # 计算总秒数
    total_seconds = minutes * 60 + seconds + milliseconds / 1000.0
    return total_seconds

def process_with_time(file_src, file_ref, lyric_time, vecmatch_debug_probe, dtw_match):
    print(file_src)
    payload = {
        "ref_wave_path": file_ref,
        "wav_wave_path": file_src,
        "out_wave_path": ["/tmp/process_with_time.mp3"], # 允许使用数组，但是shift必须也是数组，并且长度要和out_wave_path一致
        "shift": [0], 
        "samoye_only": False,#为True时，直接执行samoye，后面的参数全部失效
        "f0_compare": "L1", #可选L1、mean、median、kmeans，为其他时不进行f0对齐
        "available_note_ratio": 0.8, #使用多少比例的音符进行f0对齐
        "time_shift": "seg",  #all或者seg，seg模式下，会沿长停顿把音频切开进行分段处理，all模式下直接整体处理，为其他时不进行时间对齐
        "spk_wave_path": None, #选择另一个音色重建samoye
        "dtw_match": dtw_match, #可选whisper、hubert，为其他时不进行dtw对齐
        "sentences": lyric_time, #可选，只对这些地方进行dtw对齐（单位：秒）
        "vecmatch_debug_probe": vecmatch_debug_probe
    }
    payload = convert_numpy(payload)
    # print("Payload for request:", json.dumps(payload, indent=2))
    
    resp = requests.post(SERVER_URL, json=payload)

    print("Status Code:", resp.status_code)
    # print("Response:")
    # print(json.dumps(resp.json(), indent=2))
    os.system("rm /tmp/process_with_time.mp3")
    # with open(file_out_3.replace(".mp3", ".json"), "w") as f:
    #     json.dump(resp.json(), f, indent=2)
    return resp.json()["vecmatch_debug_probe_result"]


with open("data/tmp/datalist.csv", "r") as f:
    reader = csv.reader(f)
    data_list = list(reader)

with open("data/tmp/datalist_debug.csv", "w") as f:
    writer = csv.writer(f)
    for i in range(0, len(data_list)):
        audio_url = data_list[i][1]
        music_id = data_list[i][2]
        ref_wave_path = "/data/nfs/vocals_3/" + music_id[:2] + "/" + music_id[2:4] + "/" + music_id + ".m4a"
        audio_path = "data/tmp/audio/" + audio_url.split("/")[-1]
        if not os.path.exists(audio_path):
            print("Downloading audio from URL:", audio_url)
            os.system("wget {} -O {}".format(audio_url, audio_path))
        debug_time_begin = time_to_seconds(data_list[i][4])
        debug_time_end = time_to_seconds(data_list[i][5])
        try:
            lyric = parse_lyric(music_id)
            lyric_time = [[float(lyric[i]["s_time"]), float(lyric[i]["e_time"])] for i in range(len(lyric))]
            res_whisper = process_with_time(audio_path, ref_wave_path, lyric_time, [[debug_time_begin, debug_time_end]], "whisper")
            res_contact = process_with_time(audio_path, ref_wave_path, lyric_time, [[debug_time_begin, debug_time_end]], "contact")
            print("Debug result for audio {}: {} {}".format(audio_url, res_whisper, res_contact))
            writer.writerow(data_list[i] + [res_whisper[0], res_contact[0]])
        except Exception as e:
            print("Error processing audio {}: {}".format(audio_url, str(e)))
