import sys
import os
import subprocess
import tempfile
import csv
import math
from textgrid import TextGrid
import numpy as np
from difflib import SequenceMatcher
from scipy.optimize import linear_sum_assignment
import argparse


CURRENT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.append(CURRENT_PATH)
SAMOYE_PATH = os.path.join(CURRENT_PATH, "samoye")

def get_pitch(wave_path, pit_path):
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "pitch", "inference.py"), "-w", wave_path, "-p", pit_path])

def get_ppg(wave_path, ppg_path):
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "whisper_svc", "inference.py"), "-w", wave_path, "-p", ppg_path])

def get_vec(wave_path, vec_path):
    subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "hubert", "inference.py"), "-w", wave_path, "-v", vec_path])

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

        subprocess.run([sys.executable, os.path.join(SAMOYE_PATH, "svc_inference.py"),
                        "--config", os.path.join(SAMOYE_PATH, "configs", "sovits_spk_1700h.yaml"),
                        "--model", os.path.join(SAMOYE_PATH, "sovits_spk_1700h_0020.pt"),
                        "--spk", ref_path,
                        "--wave", wave_path,
                        "--out_file", out_path,
                        "--ppg", ppg_path,
                        "--vec", vec_path,
                        "--pit", pit_path,
                        "--shift", str(shift)])
    except Exception as e:
        print(f"Error during Samoye processing: {e}")
    finally:
        if ppg_temp is not None:
            ppg_temp.close()
        if vec_temp is not None:
            vec_temp.close()
        if pit_temp is not None:
            pit_temp.close()

def extract_phones(textgrid_path):
    tg = TextGrid.fromFile(textgrid_path)

    phone_tier = None
    for tier in tg.tiers:
        if tier.name.lower() == "phones":
            phone_tier = tier
            break

    if phone_tier is None:
        raise RuntimeError("phones tier not found")

    phones = []
    for itv in phone_tier:
        p = itv.mark.strip()
        if not p or p == "sil":
            continue
        phones.append({
            "phone": p,
            "start": itv.minTime,
            "end": itv.maxTime
        })
    return phones

def center_time(seg):
    return (seg[0] + seg[1]) / 2


def lyric_similarity(a, b):
    if not a or not b or a == "<unk>" or b == "<unk>":
        return 0.0
    return SequenceMatcher(None, a, b).ratio()


def build_similarity_matrix(
    A,
    B,
    max_time_diff=5.0,
    max_length_ratio=0.5,
    time_sigma=2.0
):
    n, m = len(A), len(B)
    S = np.zeros((n, m))

    for i, a in enumerate(A):
        for j, b in enumerate(B):
            # 1. 时间区间距离
            time_dist = interval_distance(a, b)
            if time_dist > max_time_diff:
                continue

            # 2. 片段长度差约束
            if length_diff_ratio(a, b) > max_length_ratio:
                continue

            # 3. 歌词相似度
            lyric_sim = lyric_similarity(a[2], b[2])
            if lyric_sim <= 0:
                continue

            # 4. 时间惩罚（可选但强烈推荐）
            time_weight = np.exp(-time_dist / time_sigma)

            S[i, j] = lyric_sim * time_weight

    return S

def segment_length(seg):
    return seg[1] - seg[0]

def length_diff_ratio(seg_a, seg_b):
    la = segment_length(seg_a)
    lb = segment_length(seg_b)
    return abs(la - lb) / max(la, lb)

def interval_distance(seg_a, seg_b):
    a_start, a_end = seg_a[0], seg_a[1]
    b_start, b_end = seg_b[0], seg_b[1]

    return max(b_start - a_end, a_start - b_end, 0.0)


def match_words(A, B, max_time_diff=2):
    S = build_similarity_matrix(A, B, max_time_diff)

    # 匈牙利算法是“最小化成本”，所以取负
    cost = -S
    row_ind, col_ind = linear_sum_assignment(cost)

    matches = []
    for i, j in zip(row_ind, col_ind):
        if S[i, j] > 0:  # 可以设阈值，如 >0.3
            matches.append({
                "A_index": i,
                "B_index": j,
                "A_word": A[i][2],
                "B_word": B[j][2],
                "A_time": A[i][:2],
                "B_time": B[j][:2],
                "similarity": S[i, j],
                "time_diff": abs(center_time(A[i]) - center_time(B[j]))
            })
    return matches


def load_textgrid(textgrid_path):
    tg = TextGrid.fromFile(textgrid_path)
    return tg

def f0_match_using_mfa(ref_tg_path, wav_tg_path, f0_ref_path, f0_wav_path, f0_out_path, max_time_diff=5):
    pm_ref = load_textgrid(ref_tg_path)
    pm_wav = load_textgrid(wav_tg_path)
    pm_ref = [(tier.minTime, tier.maxTime, tier.mark) for tier in pm_ref[0]]
    pm_wav = [(tier.minTime, tier.maxTime, tier.mark) for tier in pm_wav[0]]
    matches = match_words(pm_ref, pm_wav, max_time_diff=max_time_diff)
    # 读取 f0 数据
    with open(f0_ref_path, "r", encoding="utf-8") as f:
        f0_ref_lines = f.readlines()
    with open(f0_wav_path, "r", encoding="utf-8") as f:
        f0_wav_lines = f.readlines()
    f0_wav_timeline = [line.strip().split(",")[0] for line in f0_wav_lines]
    f0_ref_list = [int(line.strip().split(",")[1]) for line in f0_ref_lines]
    f0_wav_list = [int(line.strip().split(",")[1]) for line in f0_wav_lines]
    # 每列10毫秒
    for i in range(min(len(f0_wav_list), len(f0_ref_list))):
        f0_wav_list[i] = f0_ref_list[i] # 默认全部替换
    for match in matches:
        ref_start = int(match["A_time"][0] * 100)
        ref_end = int(match["A_time"][1] * 100)
        wav_start = int(match["B_time"][0] * 100)
        wav_end = int(match["B_time"][1] * 100)
        # 提取 f0 数据
        ref_f0 = f0_ref_list[ref_start:ref_end]
        # 把ref_f0重采样到 wav_f0 的长度
        len_ref_f0 = len(ref_f0)
        len_wav_f0 = wav_end - wav_start
        if len_ref_f0 != len_wav_f0:
            ref_f0 = np.interp(np.linspace(0, len_ref_f0 - 1, len_wav_f0), np.arange(len_ref_f0), ref_f0)
        for i, f0 in enumerate(ref_f0):
            f0_wav_list[wav_start + i] = f0
        print(f"Matched {match['A_word']} with {match['B_word']} at {match['A_time']} and {match['B_time']} {len_ref_f0}->{len_wav_f0}")
    
    with open(f0_out_path, "w", encoding="utf-8") as f:
        for i, f0 in enumerate(f0_wav_list):
            f.write(f"{f0_wav_timeline[i]},{round(f0)}\n")

def get_f0_delta(
        f0_ref_path, 
        f0_wav_path, 
        method="mean", #使用 "mean" 或 "median"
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
    else:
        raise ValueError(f"Unknown method: {method}")
    # print(f"ref: {f0_ref}, wav: {f0_wav}")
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
    ):
    # 生成临时 f0 文件
    f0_ref_temp = None
    f0_wav_temp = None
    f0_out_temp = None
    if f0_ref_path is None:
        f0_ref_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
        f0_ref_path = f0_ref_temp.name
        get_pitch(ref_wave_path, f0_ref_path)
    if f0_wav_path is None:
        f0_wav_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
        f0_wav_path = f0_wav_temp.name
        get_pitch(wav_wave_path, f0_wav_path)
    if f0_out_path is None:
        f0_out_temp = tempfile.NamedTemporaryFile(suffix=".txt", delete=True)
        f0_out_path = f0_out_temp.name

    try:
        if use_f0_compare:
            f0_delta = get_f0_delta(
                f0_ref_path,
                f0_wav_path,
                method=compare_method,
                available_note_ratio=available_note_ratio
            )
            print("f0_delta:", f0_delta)
            octave_shift = round(f0_delta)
            print("octave_shift:", octave_shift)
            freq_shift = 2 ** octave_shift
            print("freq_shift:", freq_shift)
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
            do_samoye(wav_wave_path, wav_wave_path, out_wave_path, shift=0, pit_path=f0_out_path)
        else:
            do_samoye(wav_wave_path, wav_wave_path, out_wave_path, shift=0, pit_path=f0_ref_path)
    finally:
        if f0_ref_temp is not None:
            f0_ref_temp.close()
        if f0_wav_temp is not None:
            f0_wav_temp.close()
        if f0_out_temp is not None:
            f0_out_temp.close()


def test_extract_phones():
    phones_A = extract_phones("output_A/song.TextGrid")
    phones_B = extract_phones("output_B/song.TextGrid")

    if len(phones_A) != len(phones_B):
        raise RuntimeError(
            f"Phone count mismatch: A={len(phones_A)}, B={len(phones_B)}"
        )

    with open("phoneme_alignment.csv", "w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow([
            "phoneme",
            "start_A", "end_A",
            "start_B", "end_B"
        ])

        for pa, pb in zip(phones_A, phones_B):
            if pa["phone"] != pb["phone"]:
                print(
                    "WARNING phone mismatch:",
                    pa["phone"], pb["phone"]
                )

            writer.writerow([
                pa["phone"],
                f"{pa['start']:.6f}",
                f"{pa['end']:.6f}",
                f"{pb['start']:.6f}",
                f"{pb['end']:.6f}",
            ])
            
def main():
    parser = argparse.ArgumentParser(
        description="Samoye-based pitch / f0 alignment toolkit"
    )
    subparsers = parser.add_subparsers(
        dest="command", required=True
    )

    # ========== samoye ==========
    p_samoye = subparsers.add_parser(
        "samoye", help="Run Samoye inference"
    )
    p_samoye.add_argument("--wav", required=True, help="Input wav")
    p_samoye.add_argument("--ref", required=True, help="Reference speaker wav")
    p_samoye.add_argument("--out", required=True, help="Output wav")
    p_samoye.add_argument("--ppg", default=None)
    p_samoye.add_argument("--vec", default=None)
    p_samoye.add_argument("--pit", default=None)
    p_samoye.add_argument("--shift", type=float, default=0)

    # ========== f0-replace ==========
    p_f0 = subparsers.add_parser(
        "f0-replace", help="Replace wav f0 using reference"
    )
    p_f0.add_argument("--ref", required=True, help="Reference wav")
    p_f0.add_argument("--wav", required=True, help="Target wav")
    p_f0.add_argument("--out", required=True, help="Output wav")

    p_f0.add_argument("--f0-ref", default=None)
    p_f0.add_argument("--f0-wav", default=None)
    p_f0.add_argument("--f0-out", default=None)

    p_f0.add_argument(
        "--use-f0-compare", action="store_true",
        help="Enable octave auto matching"
    )
    p_f0.add_argument(
        "--compare-method", choices=["mean", "median"],
        default="median"
    )
    p_f0.add_argument(
        "--available-note-ratio", type=float, default=0.3
    )

    # ========== mfa-f0-match ==========
    p_mfa = subparsers.add_parser(
        "mfa-f0-match", help="Match f0 using MFA TextGrid"
    )
    p_mfa.add_argument("--ref", required=True, help="Reference wav")
    p_mfa.add_argument("--wav", required=True, help="Target wav")
    p_mfa.add_argument("--out", required=True, help="Output wav")

    p_mfa.add_argument("--ref-textgrid", required=True)
    p_mfa.add_argument("--wav-textgrid", required=True)

    p_mfa.add_argument("--f0-ref", required=True)
    p_mfa.add_argument("--f0-wav", required=True)
    p_mfa.add_argument("--f0-out", required=True)

    p_mfa.add_argument(
        "--max-time-diff", type=float, default=2.0
    )

    args = parser.parse_args()

    # ========== dispatch ==========
    if args.command == "samoye":
        do_samoye(
            wave_path=args.wav,
            ref_path=args.ref,
            out_path=args.out,
            ppg_path=args.ppg,
            vec_path=args.vec,
            pit_path=args.pit,
            shift=args.shift
        )

    elif args.command == "f0-replace":
        render_f0_replace(
            ref_wave_path=args.ref,
            wav_wave_path=args.wav,
            out_wave_path=args.out,
            f0_ref_path=args.f0_ref,
            f0_wav_path=args.f0_wav,
            f0_out_path=args.f0_out,
            use_f0_compare=args.use_f0_compare,
            compare_method=args.compare_method,
            available_note_ratio=args.available_note_ratio
        )

    elif args.command == "mfa-f0-match":
        f0_match_using_mfa(
            args.ref_textgrid,
            args.wav_textgrid,
            args.f0_ref,
            args.f0_wav,
            args.f0_out,
            max_time_diff=args.max_time_diff
        )
        do_samoye(
            args.wav,
            args.ref,
            args.out,
            pit_path=args.f0_out,
            shift=0
        )

if __name__ == "__main__":
    main()
