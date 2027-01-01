"""Classic keypoint alignment with zero-initialized learned residual shifts."""

import bisect
import math

import numpy as np
import pyloudnorm as pyln
import torch
from scipy.signal import find_peaks
from torch import nn

from time_shift import optimal_shift_bounded
from time_shift_inliers import max_inliers_shift_bounded


class NeuralKeypointAligner(nn.Module):
    def __init__(self, sample_rate=48000, hidden_dim=8):
        super().__init__()
        self.sample_rate = int(sample_rate)
        self.hidden_dim = int(hidden_dim)
        self.encoder = nn.Sequential(
            nn.Conv1d(2, hidden_dim, kernel_size=5, padding=2),
            nn.ReLU(),
            nn.Conv1d(hidden_dim, hidden_dim, kernel_size=3, padding=1),
            nn.ReLU(),
        )
        self.global_shift_head = nn.Linear(hidden_dim, 1)
        self.segment_shift_head = nn.Linear(hidden_dim, 1)
        self.register_buffer("peak_prominence", torch.tensor(0.4))
        self.register_buffer("inlier_tolerance_sec", torch.tensor(0.1))
        self.register_buffer("global_bound_sec", torch.tensor(2.0))
        self.reset_residual_heads()

    def reset_residual_heads(self):
        nn.init.zeros_(self.global_shift_head.weight)
        nn.init.zeros_(self.global_shift_head.bias)
        nn.init.zeros_(self.segment_shift_head.weight)
        nn.init.zeros_(self.segment_shift_head.bias)

    def get_config(self):
        return {"sample_rate": self.sample_rate, "hidden_dim": self.hidden_dim}

    @staticmethod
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

    def _lufs_available(self, ori, ref):
        ori_lufs = self._calc_lufs_per_second(ori, self.sample_rate)
        ref_lufs = self._calc_lufs_per_second(ref, self.sample_rate)
        return [
            ori_lufs[i] > -40 and ref_lufs[i] > -40
            for i in range(min(len(ori_lufs), len(ref_lufs)))
        ]

    @staticmethod
    def _items_in_range(data, start, end):
        left = bisect.bisect_left(data, start)
        right = bisect.bisect_right(data, end)
        yield from data[left:right]

    def estimate(self, ori_wav, ref_wav, ori_f0, ref_f0):
        lufs_avail = self._lufs_available(ori_wav, ref_wav)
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
            np.array(ori_curve),
            height=0,
            distance=5,
            prominence=float(self.peak_prominence),
        )
        peaks_ref, _ = find_peaks(
            np.array(ref_curve),
            height=0,
            distance=5,
            prominence=float(self.peak_prominence),
        )
        peaks_ori_sec = [float(x / 100) for x in peaks_ori]
        peaks_ref_sec = [float(x / 100) for x in peaks_ref]
        bound = float(self.global_bound_sec)
        try:
            global_shift = optimal_shift_bounded(
                peaks_ori_sec, peaks_ref_sec, k_max=bound, k_min=-bound
            )
        except Exception:
            global_shift = 0

        shifted_peaks_ori = peaks_ori.copy()
        shifted_peaks_ori_sec = peaks_ori_sec.copy()
        for i in range(len(shifted_peaks_ori)):
            shifted_peaks_ori[i] += global_shift * 100
            shifted_peaks_ori_sec[i] += global_shift

        filled = [False] * len(lufs_avail)
        for i in range(len(lufs_avail)):
            filled[i] = lufs_avail[i]
            if i >= 1 and lufs_avail[i - 1]:
                filled[i] = True
            if i + 1 < len(lufs_avail) and lufs_avail[i + 1]:
                filled[i] = True

        loud_status = []
        current_status = False
        current_start = 0
        for i in range(len(filled)):
            if filled[i] != current_status:
                loud_status.append((current_start, i, current_status))
                current_status = filled[i]
                current_start = i
        if current_start != len(filled):
            loud_status.append((current_start, len(filled), current_status))

        plans = []
        for i in range(len(loud_status)):
            if not loud_status[i][2]:
                continue
            move_before = self.sample_rate
            move_after = self.sample_rate
            if i > 0:
                left = loud_status[i - 1]
                move_before = self.sample_rate * (left[1] - left[0])
            elif i == 0:
                move_before = 0
            if i < len(loud_status) - 1:
                right = loud_status[i + 1]
                move_after = self.sample_rate * (right[1] - right[0])

            seg_ref = [
                x * self.sample_rate
                for x in self._items_in_range(
                    peaks_ref_sec, loud_status[i][0], loud_status[i][1]
                )
            ]
            seg_ori = [
                x * self.sample_rate
                for x in self._items_in_range(
                    shifted_peaks_ori_sec, loud_status[i][0], loud_status[i][1]
                )
            ]
            raw_shift = max_inliers_shift_bounded(
                seg_ori,
                seg_ref,
                float(self.inlier_tolerance_sec) * self.sample_rate,
                -min(move_before, self.sample_rate),
                min(move_after, self.sample_rate),
            )[0]
            plans.append(
                {
                    "begin_sec": loud_status[i][0],
                    "end_sec": loud_status[i][1],
                    "raw_shift_samples": raw_shift,
                    "k_min_samples": -min(move_before, self.sample_rate),
                    "k_max_samples": min(move_after, self.sample_rate),
                    "ori_peaks_samples": np.asarray(seg_ori, dtype=np.float32),
                    "ref_peaks_samples": np.asarray(seg_ref, dtype=np.float32),
                }
            )

        return {
            "lufs_available": lufs_avail,
            "lufs_available_filled": filled,
            "ori_curve": np.asarray(ori_curve),
            "ref_curve": np.asarray(ref_curve),
            "peaks_ori": peaks_ori,
            "peaks_ref": peaks_ref,
            "peaks_ori_sec": shifted_peaks_ori_sec,
            "peaks_ref_sec": peaks_ref_sec,
            "global_shift_classic_sec": global_shift,
            "loud_status": loud_status,
            "plans": plans,
        }

    def residual_shifts(self, ori_curve, ref_curve, plans):
        curves = np.stack((ori_curve, ref_curve), axis=0).astype(np.float32)
        device = self.peak_prominence.device
        x = torch.from_numpy(curves).unsqueeze(0).to(device)
        context = self.encoder(x)
        global_residual = self.global_shift_head(context.mean(dim=-1)).reshape(())
        segment_residuals = []
        frames = context.shape[-1]
        for plan in plans:
            begin = max(0, int(plan["begin_sec"] * 100))
            end = min(frames, int(plan["end_sec"] * 100))
            if begin >= frames:
                pooled = context.mean(dim=-1)
            else:
                end = max(begin + 1, end)
                end = min(end, frames)
                pooled = context[..., begin:end].mean(dim=-1)
            segment_residuals.append(self.segment_shift_head(pooled).reshape(()))
        return global_residual, segment_residuals

    @staticmethod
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

    def apply(self, ori_wav, state, global_shift_sec, segment_residuals_sec):
        global_samples = int(global_shift_sec * self.sample_rate)
        wav = ori_wav.copy()
        if global_samples > 0:
            wav = np.concatenate((np.zeros(global_samples), wav))
        elif global_samples < 0:
            wav = np.concatenate(
                (wav[-global_samples:], np.zeros(-global_samples))
            )

        raw_shifts = []
        final_shifts = []
        segment_shifts = []
        for plan, residual in zip(state["plans"], segment_residuals_sec):
            raw = plan["raw_shift_samples"]
            shift = round(raw + float(residual) * self.sample_rate)
            raw_shifts.append(raw)
            final_shifts.append(shift)
            self._copy_segment(
                wav,
                plan["begin_sec"] * self.sample_rate,
                plan["end_sec"] * self.sample_rate,
                shift,
            )
            segment_shifts.append(
                (plan["begin_sec"], plan["end_sec"], shift / self.sample_rate)
            )

        return wav, raw_shifts, final_shifts, segment_shifts, global_samples

    def forward(self, ori_wav, ref_wav, ori_f0, ref_f0, use_residual=True):
        state = self.estimate(ori_wav, ref_wav, ori_f0, ref_f0)
        if use_residual:
            global_residual, segment_residuals = self.residual_shifts(
                state["ori_curve"], state["ref_curve"], state["plans"]
            )
            global_residual = float(global_residual.detach().cpu())
            segment_residuals = [
                float(value.detach().cpu()) for value in segment_residuals
            ]
        else:
            global_residual = 0.0
            segment_residuals = [0.0] * len(state["plans"])

        global_shift = state["global_shift_classic_sec"] + global_residual
        wav, raw, final, seg_shifts, global_samples = self.apply(
            ori_wav, state, global_shift, segment_residuals
        )
        return {
            **state,
            "waveform": wav,
            "global_shift_sec": global_shift,
            "global_shift_samples": global_samples,
            "global_residual_sec": global_residual,
            "segment_residuals_sec": segment_residuals,
            "raw_segment_shifts": raw,
            "final_segment_shifts": final,
            "segment_shifts": seg_shifts,
        }
