import os
import sys
import subprocess
import tempfile
import librosa
import numpy as np

SAMOYE_PATH = "/data/code/PythonProjects/DiffPitcher/samoye/"

def get_pitch(wave_path, pit_path):
    assert os.path.exists(wave_path)
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "pitch", "inference.py"), "-w", wave_path, "-p", pit_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def get_ppg(wave_path, ppg_path):
    assert os.path.exists(wave_path)
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "whisper_svc", "inference.py"), "-w", wave_path, "-p", ppg_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def get_vec(wave_path, vec_path):
    assert os.path.exists(wave_path)
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "hubert", "inference.py"), "-w", wave_path, "-v", vec_path], stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)

def do_samoye(wave_path, ref_path, out_path, ppg_path=None, vec_path=None, pit_path=None, shift=0):
    try:
        # 如果没有提供 ppg/vec/pit，则生成临时文件
        ppg_temp = None
        vec_temp = None
        pit_temp = None
        if ppg_path is None:
            ppg_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True) # 不创建实际文件
            ppg_path = ppg_temp.name
            get_ppg(wave_path, ppg_path)
        if vec_path is None:
            vec_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True)
            vec_path = vec_temp.name
            get_vec(wave_path, vec_path)
        if pit_path is None:
            pit_temp = tempfile.NamedTemporaryFile(suffix=".npy", delete=True)
            pit_path = pit_temp.name
            get_pitch(wave_path, pit_path)
        
        # 测试whisper dtw
        # with tempfile.NamedTemporaryFile(suffix=".npy", delete=True) as ref_ppg_temp:
        #     ref_ppg_path = ref_ppg_temp.name
        #     get_ppg(ref_path, ref_ppg_path)
        #     # get_dtw(ppg_path, ref_ppg_path)

        # np.load(ppg_path, allow_pickle=True)

        subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "svc_inference.py"),
                        "--config", os.path.join(SAMOYE_PATH, "configs", "sovits_spk_1700h.yaml"),
                        "--model", os.path.join(SAMOYE_PATH, "sovits_spk_1700h_0020.pt"),
                        "--spk", ref_path,
                        "--wave", wave_path,
                        "--out_file", out_path,
                        "--ppg", ppg_path,
                        "--vec", vec_path,
                        "--pit", pit_path,
                        "--shift", str(int(shift))],
                       stdout=subprocess.DEVNULL, stderr=subprocess.DEVNULL)
    except Exception as e:
        print(f"Error during Samoye processing: {e}")
    finally:
        if ppg_temp is not None:
            ppg_temp.close()
        if vec_temp is not None:
            vec_temp.close()
        if pit_temp is not None:
            pit_temp.close()

def get_dtw(wav_tensor_path, ref_tensor_path, max_shift_sec=10.0, frame_hop_sec=0.02):
    wav_tensor = np.load(wav_tensor_path, allow_pickle=True)
    ref_tensor = np.load(ref_tensor_path, allow_pickle=True)
    return get_dtw_vec(wav_tensor, ref_tensor, max_shift_sec, frame_hop_sec)

def get_dtw_vec(wav_tensor,
                ref_tensor,
                max_shift_sec=3,
                frame_hop_sec=0.02):

    max_shift_frames = int(max_shift_sec / frame_hop_sec)

    N = len(wav_tensor)
    M = len(ref_tensor)

    # 保证终点在band内
    max_shift_frames = max(max_shift_frames, abs(N - M))

    D, wp = librosa.sequence.dtw(
        X=wav_tensor.T,
        Y=ref_tensor.T,
        metric="cosine",
        band_rad=max_shift_frames
    )

    # -------- 关键：恢复旧格式 --------
    wav_time_map = np.full(N, -1, dtype=np.int32)

    # wp 是从终点往回的，需要翻转
    wp = wp[::-1]

    for i, j in wp:
        if wav_time_map[i] == -1:
            wav_time_map[i] = j

    # 填补空洞（前向填充）
    last = 0
    for i in range(N):
        if wav_time_map[i] == -1:
            wav_time_map[i] = last
        else:
            last = wav_time_map[i]

    return wav_time_map.tolist()

def dtw_upsample(dtw_list):
    # 把网格放大两倍
    res = []
    for i in range(len(dtw_list)):
        res.append(dtw_list[i]*2)
        res.append(dtw_list[i]*2 + 1)
    return res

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

def render_f0_replace_shifted(
        ref_wave_path,
        wav_wave_path,
        out_wave_path,
        shift=0,
        spk_wave_path=None,
        freq_shift=1
    ):
    # 生成临时 f0 文件
    if spk_wave_path is None:
        spk_wave_path = wav_wave_path

    f0_ref_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
    f0_ref_path = f0_ref_temp.name
    print("Generating f0 for ref_wave_path:", ref_wave_path, "->", f0_ref_path)
    get_pitch(ref_wave_path, f0_ref_path)

    f0_wav_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
    f0_wav_path = f0_wav_temp.name
    print("Generating f0 for wav_wave_path:", wav_wave_path, "->", f0_wav_path)
    get_pitch(wav_wave_path, f0_wav_path)

    f0_out_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
    f0_out_path = f0_out_temp.name
    
    # 生成临时ppg文件
    ppg_ref_temp = None
    ppg_wav_temp = None
    ppg_wav_path = None

    print("render_f0_replace: f0_ref_path:", f0_ref_path)
    print("render_f0_replace: f0_wav_path:", f0_wav_path)
    print("render_f0_replace: f0_out_path:", f0_out_path)
    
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
    do_samoye(wav_wave_path, spk_wave_path, out_wave_path, shift=shift, pit_path=f0_out_path, ppg_path=ppg_wav_path)
    f0_ref_temp.close()
    f0_wav_temp.close()
    f0_out_temp.close()
    ppg_ref_temp.close()
    ppg_wav_temp.close()

if __name__ == "__main__":
    render_f0_replace_shifted(
        ref_wave_path="ref.wav",
        wav_wave_path="wav.wav",
        out_wave_path="out.wav",
        shift=0,
        spk_wave_path="spk.wav",
        freq_shift=1
    )