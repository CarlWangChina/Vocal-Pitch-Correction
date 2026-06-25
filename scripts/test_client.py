import requests
import json

SERVER_URL = "http://192.168.111.14:8000/render"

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
    "f0_method": "rmvpe",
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

payload = {
    # "f0_method": "rmvpe",
    'ref_wave_path': '/data/nfs/vocals_3/44/63/446386.m4a', 
    'wav_wave_path': '/data/nfs/tmp/21fc4984-3e10-11f1-971f-78ac44a036ca_446386.wav', 
    'out_wave_path': '/data/code/PythonProjects/DiffPitcher/dynamic-pitchshift/21fc4984-3e10-11f1-971f-78ac44a036ca_446386_newnew_model.wav', 
    'sentences': [
        [16.8, 20.76], 
        [22.54, 25.72], 
        [28.28, 32.16], 
        [33.97, 37.43], 
        [40.05, 43.69], 
        [44.32, 48.1], 
        [51.42, 55.07], 
        [55.7, 61.42], 
        [65.02, 70.03], 
        [70.78, 74.43], 
        [76.48, 81.05], 
        [81.82, 85.82], 
        [87.92, 92.87], 
        [93.64, 97.25], 
        [99.34, 104.03999999999999], 
        [104.68, 109.42], 
        [139.63, 143.66], 
        [145.34, 148.57999999999998], 
        [151.07999999999998, 155.1], 
        [156.77, 160.34], 
        [162.84, 166.56], 
        [167.14, 171.18], 
        [174.24, 177.93], 
        [178.54, 184.12], 
        [185.03, 190.07], 
        [190.72, 194.58], 
        [196.43, 201.15], 
        [201.76, 206.2], 
        [207.89, 212.84], 
        [213.57, 217.62], 
        [219.3, 224.06], 
        [224.62, 228.85], 
        [230.76, 235.78], 
        [236.41, 240.32], 
        [242.12, 246.84], 
        [247.48, 252.08], 
        [253.54, 258.59], 
        [259.26, 263.42], 
        [265.0, 269.85], 
        [270.3, 274.87], 
        [276.46, 281.36], 
        [282.01, 288.42]
    ], 
    'shift': 0, 
    'samoye_only': False, 
    'f0_compare': 'L1', 
    'available_note_ratio': 0.8, 
    'time_shift': 'seg', 
    'spk_wave_path': None, 
    'dtw_match': 'whisper'
}
print("Sending request...")

resp = requests.post(SERVER_URL, json=payload)

print("Status Code:", resp.status_code)
print("Response:")
print(json.dumps(resp.json(), indent=2))