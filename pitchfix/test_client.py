import requests
import json

SERVER_URL = "http://127.0.0.1:8000/render"

payload = {
    "ref_wave_path": "outputs/52首diffpitch修音高歌曲音频/444234年轮815分/444234年轮815分-原唱干声.wav",
    "wav_wave_path": "outputs/audio_test_20260130/444234年轮815分/用户演唱干声.wav",
    "out_wave_path": "test.mp3", # 允许使用数组，但是shift必须也是数组，并且长度要和out_wave_path一致
    "shift": 0, 
    "samoye_only": False,#为True时，直接执行samoye，后面的参数全部失效
    "f0_compare": "L1", #可选L1、mean、median、kmeans，为其他时不进行f0对齐
    "available_note_ratio": 0.8, #使用多少比例的音符进行f0对齐
    "time_shift": "seg",  #all或者seg，seg模式下，会沿长停顿把音频切开进行分段处理，all模式下直接整体处理，为其他时不进行时间对齐
    "spk_wave_path": None, #选择另一个音色重建samoye
    "dtw_match": "contact", #可选whisper、hubert，为其他时不进行dtw对齐
    "max_do_vec_math_avg_cost": 0.4, #进行dtw对齐的最大平均cost，超过这个值则跳过dtw对齐，直接返回原f0（仅当dtw_match参数有效时使用）
    "max_do_render_avg_cost":0.45, #进行渲染的最大平均cost，超过这个值则跳过渲染，直接返回原音频（仅当sentences参数正常工作时使用）
    "sentences": [ #可选，只对这些地方进行dtw对齐（单位：秒）
        [0, 30]
    ]
}

print("Sending request...")

resp = requests.post(SERVER_URL, json=payload)

print("Status Code:", resp.status_code)
print("Response:")
print(json.dumps(resp.json(), indent=2))