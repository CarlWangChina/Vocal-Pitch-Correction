import torch
from qwen_asr import Qwen3ASRModel
import numpy as np
import soundfile as sf
from pypinyin import lazy_pinyin

def extract_items(asr_result):
    return [(i.text, i.start_time, i.end_time) for i in asr_result.items]


def to_pinyin_seq(chars):
    return [lazy_pinyin(c)[0] for c in chars]


# -----------------------------
# LCS
# -----------------------------
def lcs_align(a, b):

    n = len(a)
    m = len(b)

    dp = [[0]*(m+1) for _ in range(n+1)]

    for i in range(n):
        for j in range(m):
            if a[i] == b[j]:
                dp[i+1][j+1] = dp[i][j] + 1
            else:
                dp[i+1][j+1] = max(dp[i][j+1], dp[i+1][j])

    i, j = n, m
    pairs = []

    while i>0 and j>0:
        if a[i-1] == b[j-1]:
            pairs.append((i-1,j-1))
            i-=1
            j-=1
        elif dp[i-1][j] > dp[i][j-1]:
            i-=1
        else:
            j-=1

    pairs.reverse()
    return pairs


# -----------------------------
# 打印匹配信息
# -----------------------------
def print_alignment(orig_items, ref_items, pairs):

    print("\n===== LCS MATCH RESULT =====\n")

    for oi, ri in pairs:

        oc, os, oe = orig_items[oi]
        rc, rs, re = ref_items[ri]

        op = lazy_pinyin(oc)[0]
        rp = lazy_pinyin(rc)[0]

        print(
            f"{oc}({op}) [{os:.2f}-{oe:.2f}]  "
            f"<->  "
            f"{rc}({rp}) [{rs:.2f}-{re:.2f}]"
        )


# -----------------------------
# 音频切片
# -----------------------------
def slice_audio(audio, sr, start, end):

    s = int(start * sr)
    e = int(end * sr)

    s = max(0, min(len(audio), s))
    e = max(0, min(len(audio), e))

    return audio[s:e]


# -----------------------------
# 重排音频
# -----------------------------
def reconstruct_audio(orig_items, ref_items, audio, sr):

    orig_chars = [c for c,_,_ in orig_items]
    ref_chars  = [c for c,_,_ in ref_items]

    orig_py = to_pinyin_seq(orig_chars)
    ref_py  = to_pinyin_seq(ref_chars)

    pairs = lcs_align(orig_py, ref_py)

    print_alignment(orig_items, ref_items, pairs)

    ref_end = ref_items[-1][2]
    out_len = int(ref_end * sr)

    out = np.zeros(out_len)

    for k,(oi,ri) in enumerate(pairs):

        oc, os, oe = orig_items[oi]
        rc, rs, re = ref_items[ri]

        seg = slice_audio(audio, sr, os, oe)

        start = int(rs * sr)

        # 最后一个字允许延长
        if k == len(pairs)-1:

            ref_len = int((re-rs)*sr)

            if len(seg) < ref_len:

                extend = ref_len - len(seg)

                seg = np.pad(seg,(0,extend))

        end = start + len(seg)

        if end > len(out):

            extend = end - len(out)
            out = np.pad(out,(0,extend))

        out[start:end] = seg[:end-start]

    return out


# -----------------------------
# 主函数
# -----------------------------
def rebuild_from_asr(orig_asr, ref_asr, audio_path, out_path):

    orig_items = extract_items(orig_asr)
    ref_items  = extract_items(ref_asr)

    audio, sr = sf.read(audio_path)

    if audio.ndim > 1:
        audio = audio[:,0]

    out = reconstruct_audio(orig_items, ref_items, audio, sr)

    sf.write(out_path, out, sr)


if __name__ == '__main__':
    model = Qwen3ASRModel.LLM(
        model="Qwen/Qwen3-ASR-0.6B",
        dtype=torch.float16,
        # gpu_memory_utilization=0.7,
        max_inference_batch_size=128, # Batch size limit for inference. -1 means unlimited. Smaller values can help avoid OOM.
        max_new_tokens=4096, # Maximum number of tokens to generate. Set a larger value for long audio input.
        forced_aligner="Qwen/Qwen3-ForcedAligner-0.6B",
        forced_aligner_kwargs=dict(
            dtype=torch.float16,
            device_map="cuda:1",
            # attn_implementation="flash_attention_2",
        ),
    )

    print("loaded model")

    print("原唱")
    # results = model.transcribe(
    #     audio=[
    #     "/home/xiaoyu/projects/dynamic-pitchshift/data/679632如愿642分/679632如愿-节选.wav"
    #     ],
    #     language=["Chinese", "English"], # can also be set to None for automatic language detection
    #     # return_time_stamps=True,
    # )
    results_ref = model.transcribe(
        audio="/home/xiaoyu/projects/dynamic-pitchshift/data/679632如愿642分/679632如愿-节选.wav",
        language="Chinese", # set "English" to force the language
        return_time_stamps=True,
    )
    print(results_ref[0].time_stamps)
    
    # results = model.transcribe(
    #     audio="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿642分.wav",
    #     language="Chinese", # set "English" to force the language
    #     return_time_stamps=True,
    # )
    # print(results[0].time_stamps)

    
    # results = model.transcribe(
    #     audio="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿788分.wav",
    #     language="Chinese", # set "English" to force the language
    #     return_time_stamps=True,
    # )
    # print(results[0].time_stamps)
    

    print("翻唱802")
    results_orig = model.transcribe(
        audio="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿802分.wav",
        language="Chinese", # set "English" to force the language
        return_time_stamps=True,
    )
    print(results_orig[0].time_stamps)

    rebuild_from_asr(
        orig_asr=results_orig[0].time_stamps,
        ref_asr=results_ref[0].time_stamps,
        audio_path="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿802分.wav",
        out_path="aligned_802.wav"
    )

    print("翻唱788")
    results_orig = model.transcribe(
        audio="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿788分.wav",
        language="Chinese", # set "English" to force the language
        return_time_stamps=True,
    )
    print(results_orig[0].time_stamps)
    rebuild_from_asr(
        orig_asr=results_orig[0].time_stamps,
        ref_asr=results_ref[0].time_stamps,
        audio_path="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿788分.wav",
        out_path="aligned_788.wav"
    )

    print("翻唱642")
    results_orig = model.transcribe(
        audio="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿642分.wav",
        language="Chinese", # set "English" to force the language
        return_time_stamps=True,
    )
    print(results_orig[0].time_stamps)
    rebuild_from_asr(
        orig_asr=results_orig[0].time_stamps,
        ref_asr=results_ref[0].time_stamps,
        audio_path="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/679632如愿642分.wav",
        out_path="aligned_642.wav"
    )
    
    print("录音")
    results_orig = model.transcribe(
        audio="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/如愿录音.wav",
        language="Chinese", # set "English" to force the language
        return_time_stamps=True,
    )
    print(results_orig[0].time_stamps)
    rebuild_from_asr(
        orig_asr=results_orig[0].time_stamps,
        ref_asr=results_ref[0].time_stamps,
        audio_path="/home/xiaoyu/projects/dynamic-pitchshift/data/如愿-用户节选/如愿录音.wav",
        out_path="aligned_如愿录音.wav"
    )