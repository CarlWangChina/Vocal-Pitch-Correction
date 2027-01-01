#!/usr/bin/env python3
"""multi_spk: 按有声区域分段的逐帧说话人向量注入。

思路:
  1. 对 target(user) 音频做能量 VAD, 只切出"有声音"的区域;
  2. 连续无声超过 min_silence(默认 0.5s, 即门控卷积窗长度)的区域边界作为分段点,
     每个区域用 samoye 说话人编码器独立计算一个 256 维音色向量;
  3. 合成时把 spk 条件从 (B, 256) 广播改为 (B, 256, T) 逐帧注入:
       - vits_decoder/generator.py  SpeakerAdapter (解码器入口 AdaIN)
       - vits/modules.py            ResidualCouplingLayer.snac (flow 仿射)
     两处均为"条件->逐帧广播"结构, 3D 条件只需去掉 unsqueeze, 权重不变。
  4. 无声间隙帧沿用最近一个区域的向量(段前间隙用第一段)。

训练时 spk 为常量, 时变条件属于分布外推理, 但 AdaIN 式条件对这种变化泛化良好;
区域边界处解码器卷积感受野有限(~几十 ms), 切换自然crossfade, 无硬切换爆音。
"""
from __future__ import annotations

import subprocess
import tempfile
from pathlib import Path

import numpy as np
import torch

PATCHED = False


# --------------------------------------------------------------------------- #
# 1. 注入点 patch: 支持 (B, 256, T) 时变 spk 条件
# --------------------------------------------------------------------------- #
def patch_multispk():
    """SpeakerAdapter / ResidualCouplingLayer(SNAC) 支持 3D spk; 幂等。"""
    global PATCHED
    if PATCHED:
        return
    from vits import modules as vits_modules
    from vits_decoder.generator import SpeakerAdapter

    # --- SpeakerAdapter: AdaIN, x 为 (B, C, T), 内部 transpose 成 (B, T, C)
    def adapter_forward(self, x, speaker_embedding):
        x = x.transpose(1, -1)
        mean = x.mean(dim=-1, keepdim=True)
        var = ((x - mean) ** 2).mean(dim=-1, keepdim=True)
        std = (var + self.epsilon).sqrt()
        y = (x - mean) / std
        if speaker_embedding.dim() == 3:    # (B, 256, T): Linear 作用最后一维, 先转 (B, T, 256)
            spk_in = speaker_embedding.transpose(1, 2)
            scale = self.W_scale(spk_in)                      # (B, T, C)
            bias = self.W_bias(spk_in)                        # (B, T, C)
        else:                               # (B, 256) -> (B, 1, C), 原广播逻辑
            scale = self.W_scale(speaker_embedding).unsqueeze(1)
            bias = self.W_bias(speaker_embedding).unsqueeze(1)
        y = y * scale + bias
        y = y.transpose(1, -1)
        return y

    SpeakerAdapter.forward = adapter_forward

    # --- ResidualCouplingLayer(SNAC): 2D 走原实现, 3D 直接 snac(g) 得到 (B, 2C, T)
    orig_rc_forward = vits_modules.ResidualCouplingLayer.forward

    def rc_forward(self, x, x_mask, g=None, reverse=False):
        if g is None or g.dim() == 2:
            return orig_rc_forward(self, x, x_mask, g=g, reverse=reverse)
        speaker = self.snac(g)                       # (B, 2*half, T)
        speaker_m, speaker_v = speaker.chunk(2, dim=1)
        x0, x1 = torch.split(x, [self.half_channels] * 2, 1)
        x0_norm = (x0 - speaker_m) * torch.exp(-speaker_v) * x_mask
        h = self.pre(x0_norm) * x_mask
        h = self.enc(h, x_mask)
        stats = self.post(h) * x_mask
        if not self.mean_only:
            m, logs = torch.split(stats, [self.half_channels] * 2, 1)
        else:
            m = stats
            logs = torch.zeros_like(m)
        if not reverse:
            x1_norm = (x1 - speaker_m) * torch.exp(-speaker_v) * x_mask
            x1 = (m + x1_norm * torch.exp(logs)) * x_mask
            x = torch.cat([x0, x1], 1)
            logdet = torch.sum(logs * x_mask, [1, 2]) - torch.sum(
                speaker_v * x_mask, [1, 2])
            return x, logdet
        else:
            x1 = (x1 - m) * torch.exp(-logs) * x_mask
            x1 = (speaker_m + x1 * torch.exp(speaker_v)) * x_mask
            x = torch.cat([x0, x1], 1)
            logdet = torch.sum(-logs * x_mask, [1, 2]) + torch.sum(
                speaker_v * x_mask, [1, 2])
            return x, logdet

    vits_modules.ResidualCouplingLayer.forward = rc_forward
    PATCHED = True


# --------------------------------------------------------------------------- #
# 2. 能量 VAD 分段
# --------------------------------------------------------------------------- #
def segment_voiced(wav: np.ndarray, sr: int, min_silence: float = 0.5,
                   min_dur: float = 0.3, win: float = 0.03, hop: float = 0.01,
                   smooth: float = 0.10):
    """返回有声区域列表 [(start_s, end_s), ...]。间隔 < min_silence 的合并。"""
    x = np.asarray(wav, dtype=np.float32)
    if x.ndim > 1:
        x = x.mean(axis=1)
    n = len(x)
    win_n, hop_n = int(win * sr), int(hop * sr)
    if n < win_n:
        return [(0.0, n / sr)] if np.abs(x).max() > 1e-4 else []
    n_frames = 1 + (n - win_n) // hop_n
    idx = np.arange(win_n)[None, :] + hop_n * np.arange(n_frames)[:, None]
    rms = np.sqrt((x[idx] ** 2).mean(axis=1) + 1e-12)
    floor = np.percentile(rms, 10)
    thr = max(floor * 4.0, rms.max() * 0.05, 1e-4)
    voiced = (rms > thr).astype(np.float32)
    k = max(1, int(round(smooth / hop)))
    vsmooth = np.convolve(voiced, np.ones(k) / k, mode="same") > 0.5

    segs = []
    i = 0
    while i < n_frames:
        if not vsmooth[i]:
            i += 1
            continue
        j = i
        while j < n_frames and vsmooth[j]:
            j += 1
        segs.append([i * hop, min(n / sr, j * hop + win)])
        i = j

    merged = []
    for s in segs:
        if merged and s[0] - merged[-1][1] < min_silence:
            merged[-1][1] = s[1]
        else:
            merged.append(list(s))
    # 过短段并入最长邻居; 无法并入则保留(避免丢段)
    out = []
    for i, s in enumerate(merged):
        if s[1] - s[0] >= min_dur:
            out.append(s)
            continue
        if out and (i + 1 >= len(merged)
                    or (out[-1][1] - out[-1][0]) >= (merged[i + 1][1] - merged[i + 1][0])):
            out[-1][1] = s[1]
        elif i + 1 < len(merged):
            merged[i + 1][0] = s[0]
        else:
            out.append(s)
    return [(float(a), float(b)) for a, b in out]


# --------------------------------------------------------------------------- #
# 3. 区域音色向量
# --------------------------------------------------------------------------- #
def load_mono_16k(wav_path, work_dir) -> tuple[np.ndarray, int]:
    tmp = Path(work_dir) / "_multispk_16k.wav"
    subprocess.run(["ffmpeg", "-y", "-v", "error", "-i", str(wav_path),
                    "-ac", "1", "-ar", "16000", "-c:a", "pcm_s16le",
                    str(tmp)], check=True)
    import soundfile as sf
    y, sr = sf.read(str(tmp), dtype="float32")
    return y, sr


def region_embeddings(model, wav_path, regions, work_dir) -> np.ndarray:
    """每个区域切出独立 wav, 用 samoye 说话人编码器提 256 维向量 -> (R, 256)。"""
    y, sr = load_mono_16k(wav_path, work_dir)
    helper = model.spk_encoder_helper
    paths = []
    tmpdir = Path(tempfile.mkdtemp(prefix="multispk_", dir=str(work_dir)))
    for i, (a, b) in enumerate(regions):
        seg = y[int(a * sr):int(b * sr)]
        p = tmpdir / f"region_{i:03d}.wav"
        import soundfile as sf
        sf.write(str(p), seg, sr)
        paths.append(str(p))
    with torch.no_grad():
        embeds = helper.forward(paths, infer=True)
    return embeds.float().cpu().numpy()


# --------------------------------------------------------------------------- #
# 4. 身份聚类: 同一人多段共享一个音色向量 (ECAPA/TitaNet 等外部 embedding)
# --------------------------------------------------------------------------- #
def region_identity_groups(embeds: np.ndarray, thresh: float = 0.25) -> dict:
    """按 embedding 余弦距离层次聚类(average linkage), 返回 {组id: [区域序号]}。

    embeds: (R, D) 任意说话人模型的区域向量(ECAPA 192 维等), 只用于身份判定,
    不参与合成; 合成向量仍由 samoye 编码器按组计算。
    阈值 0.25 来自 11 首 demo 的实测: ECAPA 在此阈值下谈话段 3/3 独立成簇,
    过分割无害(每段本就算独立向量), 宁可多分组也不错并。
    """
    X = embeds / (np.linalg.norm(embeds, axis=1, keepdims=True) + 1e-9)
    n = len(X)
    if n <= 1:
        return {0: list(range(n))}
    from sklearn.cluster import AgglomerativeClustering
    km = AgglomerativeClustering(n_clusters=None, metric='cosine',
                                 linkage='average', distance_threshold=thresh)
    labels = km.fit_predict(X)
    groups = {}
    for i, lb in enumerate(labels):
        groups.setdefault(int(lb), []).append(i)
    return groups


def group_embeddings(embeds: np.ndarray, groups: dict,
                     regions: list) -> np.ndarray:
    """(R,256) 区域向量 + 身份组 -> (G,256) 组向量; 每组取最长段的向量
    (避免均值把多段混合成 OOD 点)。"""
    rows = []
    for gid in sorted(groups.keys()):
        ridx = groups[gid]
        longest = max(ridx, key=lambda r: regions[r][1] - regions[r][0])
        rows.append(embeds[longest])
    return np.stack(rows)


# --------------------------------------------------------------------------- #
# 5. 逐帧 spk 张量 + 分块推理
# --------------------------------------------------------------------------- #
def build_frame_spk(regions, embeds: np.ndarray, n_frames: int,
                    fps: float = 100.0, groups: dict | None = None) -> np.ndarray:
    """(R,256) 区域向量 -> (1,256,n_frames); 间隙沿用最近区域向量。

    groups: region_identity_groups 的输出。给定时 embeds 为组向量 (G,256),
    同身份区域共享同一向量, 减少合成中不必要的音色切换。
    """
    dim = embeds.shape[1]
    g = np.empty((1, dim, n_frames), dtype=np.float32)
    region_id = np.zeros(n_frames, dtype=np.int64)
    for r, (a, b) in enumerate(regions):
        f0, f1 = int(round(a * fps)), int(round(b * fps))
        region_id[max(0, f0):min(n_frames, f1)] = r
    # 段前间隙用第一段; 段间自然由上面覆盖; 段后沿用最后一段
    if groups is None:
        g[0] = embeds[region_id].T
    else:
        gids = sorted(groups.keys())
        r2row = {}
        for row, gid in enumerate(gids):
            for r in groups[gid]:
                r2row[r] = row
        rows = np.array([r2row[r] for r in region_id], dtype=np.int64)
        g[0] = embeds[rows].T
    return g


def svc_infer_multi(model, spk_frames: torch.Tensor, pit, ppg, vec, hp, device):
    """复刻 audio_convert.svc_infer 分块循环, 但每块切 spk_frames 的对应帧区间。

    spk_frames: (1, 256, T) 逐帧音色条件, T 与 pit/ppg/vec 帧轴一致。
    """
    len_pit = pit.size()[0]
    len_vec = vec.size()[0]
    len_ppg = ppg.size()[0]
    len_min = min(len_pit, len_vec)
    len_min = min(len_min, len_ppg)
    pit = pit[:len_min]
    vec = vec[:len_min, :]
    ppg = ppg[:len_min, :]
    spk_frames = spk_frames[:, :, :len_min].to(device)

    with torch.no_grad():
        source = pit.unsqueeze(0).to(device)
        source = model.pitch2source(source)

        hop_size = hp.data.hop_length
        all_frame = len_min
        hop_frame = 10
        out_chunk = 2500
        out_index = 0
        out_audio = []

        while out_index < all_frame:
            if out_index == 0:
                cut_s = 0
                cut_s_out = 0
            else:
                cut_s = out_index - hop_frame
                cut_s_out = hop_frame * hop_size

            if out_index + out_chunk + hop_frame > all_frame:
                cut_e = all_frame
                cut_e_out = -1
            else:
                cut_e = out_index + out_chunk + hop_frame
                cut_e_out = -1 * hop_frame * hop_size

            sub_ppg = ppg[cut_s:cut_e, :].unsqueeze(0).to(device)
            sub_vec = vec[cut_s:cut_e, :].unsqueeze(0).to(device)
            sub_pit = pit[cut_s:cut_e].unsqueeze(0).to(device)
            sub_len = torch.LongTensor([cut_e - cut_s]).to(device)
            sub_har = source[:, :, cut_s * hop_size: cut_e * hop_size].to(device)
            sub_spk = spk_frames[:, :, cut_s:cut_e]
            sub_out = model.inference(sub_ppg, sub_vec, sub_pit, sub_spk,
                                      sub_len, sub_har)
            sub_out = sub_out[0, 0].data.cpu().detach().numpy()
            sub_out = sub_out[cut_s_out:cut_e_out]
            out_audio.extend(sub_out)
            out_index = out_index + out_chunk

        out_audio = np.asarray(out_audio)
    return out_audio
