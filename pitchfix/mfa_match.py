from textgrid import TextGrid
import numpy as np
import csv
from f0_match import match_words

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