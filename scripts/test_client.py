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
    "dtw_match": "whisper", #可选whisper、hubert，为其他时不进行dtw对齐
    #下面两个参数留空时有默认值，不同模式默认值不同，实际选择的值会返回到客户端
    # "max_do_vec_match_avg_cost": 1, #进行dtw对齐的最大平均cost，超过这个值则跳过dtw对齐，直接返回原f0（仅当dtw_match参数有效时使用）
    # "max_do_render_avg_cost":1, #进行渲染的最大平均cost，超过这个值则跳过渲染，直接返回原音频（仅当sentences参数正常工作时使用）
    "sentences": [ #可选，只对这些地方进行dtw对齐（单位：秒）
        [0, 30]
    ]
}

payload = {
    'ref_wave_path': '/data/nfs/vocals_3/68/37/683720.m4a', 
    'wav_wave_path': '/data/nfs/tmp/3cdc5470-226c-11f1-8f9a-78ac44a036ca_683720.wav', 
    'out_wave_path': '/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/3cdc5470-226c-11f1-8f9a-78ac44a036ca_683720_contact.mp3', 
    'sentences': [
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
        [62.86, 65.4], 
        [65.87, 69.69], 
        [70.22, 73.57], 
        [74.46000000000001, 77.88], 
        [78.4, 84.94], 
        [101.41, 102.3], 
        [102.55, 105.93], 
        [106.37, 109.58], 
        [109.58, 110.09], 
        [110.44, 115.19], 
        [115.71000000000001, 120.05], 
        [120.68, 124.88], 
        [125.57, 128.87], 
        [129.52, 133.1], 
        [133.68, 136.34], 
        [136.68, 140.64], 
        [141.07999999999998, 144.59], 
        [145.23, 148.7], 
        [148.99, 155.73], 
        [168.77, 172.5], 
        [173.06, 175.69], 
        [176.04, 179.99], 
        [180.39, 183.94], 
        [184.57, 187.94], 
        [188.34, 189.98], 
        [190.5, 195.52], 
        [196.14, 196.63], 
        [198.96, 207.42000000000002],
        [9999,99999]
    ], 
    "vecmatch_debug_probe": [[10,20]], #调试用，抓取这个区域的cost
    'shift': 0, 
    'samoye_only': False, 
    'f0_compare': 'L1', 
    'available_note_ratio': 0.8, 'time_shift': 'seg', 'spk_wave_path': None, 'dtw_match': 'contact'}

print("Sending request...")

resp = requests.post(SERVER_URL, json=payload)

print("Status Code:", resp.status_code)
print("Response:")
print(json.dumps(resp.json(), indent=2))