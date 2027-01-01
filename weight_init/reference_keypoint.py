"""Standalone transcription of Pipeline.time_shift for regression testing."""

import bisect
import math

import numpy as np
import pyloudnorm as pyln
from scipy.signal import find_peaks

from time_shift import optimal_shift_bounded
from time_shift_inliers import max_inliers_shift_bounded


def _calc_lufs_per_second(data, rate):
    if data.ndim > 1:
        data = np.mean(data, axis=1)
    meter = pyln.Meter(rate)
    loudness = meter.integrated_loudness(data)
    data = pyln.normalize.loudness(data, loudness, -15.0)
    result = {}
    for sec in range(int(len(data) / rate)):
        block = data[sec * rate : (sec + 1) * rate]
        if len(block) < rate * 0.5:
            continue
        result[sec] = meter.integrated_loudness(block)
    return result


def _lufs_available(ori, ref, rate, min_lufs=-40):
    ori_lufs = _calc_lufs_per_second(ori, rate)
    ref_lufs = _calc_lufs_per_second(ref, rate)
    return [
        ori_lufs[i] > min_lufs and ref_lufs[i] > min_lufs
        for i in range(min(len(ori_lufs), len(ref_lufs)))
    ]


def _items_in_range(data, start, end):
    left = bisect.bisect_left(data, start)
    right = bisect.bisect_right(data, end)
    yield from data[left:right]


def _copy_segment(global_wav, begin, end, shift):
    src_begin, src_end = int(begin), int(end)
    dst_begin, dst_end = int(begin + shift), int(end + shift)
    length = src_end - src_begin
    if length <= 0:
        return
    n = len(global_wav)
    if src_begin < 0 or src_end > n or dst_begin < 0 or dst_end > n:
        return
    if dst_begin > src_begin and dst_begin < src_end:
        for i in range(length - 1, -1, -1):
            global_wav[dst_begin + i] = global_wav[src_begin + i]
    else:
        for i in range(length):
            global_wav[dst_begin + i] = global_wav[src_begin + i]


def reference_time_shift(ori_wav, ref_wav, ori_f0, ref_f0, sample_rate):
    lufs_avail = _lufs_available(ori_wav, ref_wav, sample_rate)
    ori_curve, ref_curve = [], []
    for i in range(min(len(ori_f0), len(ref_f0))):
        lufs_index = i // 100
        if (
            ori_f0[i] > 0
            and ref_f0[i] > 0
            and lufs_index < len(lufs_avail)
            and lufs_avail[lufs_index]
        ):
            ori_curve.append(math.log(ori_f0[i]) / math.log(2))
            ref_curve.append(math.log(ref_f0[i]) / math.log(2))
        else:
            ori_curve.append(0)
            ref_curve.append(0)

    peaks_ori, _ = find_peaks(
        np.array(ori_curve), height=0, distance=5, prominence=0.4
    )
    peaks_ref, _ = find_peaks(
        np.array(ref_curve), height=0, distance=5, prominence=0.4
    )
    peaks_ori_sec = [float(x / 100) for x in peaks_ori]
    peaks_ref_sec = [float(x / 100) for x in peaks_ref]
    try:
        global_shift = optimal_shift_bounded(
            peaks_ori_sec, peaks_ref_sec, k_max=2, k_min=-2
        )
    except Exception:
        global_shift = 0

    global_shift_samples = int(global_shift * sample_rate)
    wav = ori_wav.copy()
    if global_shift_samples > 0:
        wav = np.concatenate((np.zeros(global_shift_samples), wav))
    elif global_shift_samples < 0:
        wav = np.concatenate(
            (wav[-global_shift_samples:], np.zeros(-global_shift_samples))
        )

    for i in range(len(peaks_ori)):
        peaks_ori[i] += global_shift * 100
        peaks_ori_sec[i] += global_shift

    filled = [False] * len(lufs_avail)
    for i in range(len(lufs_avail)):
        filled[i] = lufs_avail[i]
        if i >= 1 and lufs_avail[i - 1]:
            filled[i] = True
        if i + 1 < len(lufs_avail) and lufs_avail[i + 1]:
            filled[i] = True
    lufs_avail_filled = filled

    loud_status = []
    current_status = False
    current_start = 0
    for i in range(len(lufs_avail_filled)):
        if lufs_avail_filled[i] != current_status:
            loud_status.append((current_start, i, current_status))
            current_status = lufs_avail_filled[i]
            current_start = i
    if current_start != len(lufs_avail_filled):
        loud_status.append((current_start, len(lufs_avail_filled), current_status))

    raw_segment_shifts = []
    segment_shifts = []
    for i in range(len(loud_status)):
        if not loud_status[i][2]:
            continue
        move_before = sample_rate
        move_after = sample_rate
        if i > 0:
            left = loud_status[i - 1]
            move_before = sample_rate * (left[1] - left[0])
        elif i == 0:
            move_before = 0
        if i < len(loud_status) - 1:
            right = loud_status[i + 1]
            move_after = sample_rate * (right[1] - right[0])

        seg_ref = [
            x * sample_rate
            for x in _items_in_range(
                peaks_ref_sec, loud_status[i][0], loud_status[i][1]
            )
        ]
        seg_ori = [
            x * sample_rate
            for x in _items_in_range(
                peaks_ori_sec, loud_status[i][0], loud_status[i][1]
            )
        ]
        raw_shift = max_inliers_shift_bounded(
            seg_ori,
            seg_ref,
            0.1 * sample_rate,
            -min(move_before, sample_rate),
            min(move_after, sample_rate),
        )[0]
        shift = round(raw_shift)
        raw_segment_shifts.append(raw_shift)
        _copy_segment(
            wav,
            loud_status[i][0] * sample_rate,
            loud_status[i][1] * sample_rate,
            shift,
        )
        segment_shifts.append(
            (loud_status[i][0], loud_status[i][1], shift / sample_rate)
        )

    return {
        "waveform": wav,
        "lufs_available": lufs_avail,
        "lufs_available_filled": lufs_avail_filled,
        "ori_curve": np.asarray(ori_curve),
        "ref_curve": np.asarray(ref_curve),
        "peaks_ori": peaks_ori,
        "peaks_ref": peaks_ref,
        "peaks_ori_sec": peaks_ori_sec,
        "peaks_ref_sec": peaks_ref_sec,
        "global_shift_sec": global_shift,
        "global_shift_samples": global_shift_samples,
        "loud_status": loud_status,
        "raw_segment_shifts": raw_segment_shifts,
        "segment_shifts": segment_shifts,
    }
