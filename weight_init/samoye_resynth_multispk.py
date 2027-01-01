#!/usr/bin/env python3
"""多人音色(说话人识别)版 samoye 修音重合成, 替换 samoye_resynth_refined 的合成阶段。

与原版相同: 内容(ppg/vec)与音色来自 target(去噪后)音频, 仅 f0 曲线按 ts_map
(25Hz, gate 版含 -1) 映射参考 f0 覆盖 (25->100Hz)。
不同: 音色不是整段一个向量, 而是 VAD 分段 -> ECAPA 强制 N_SPK 聚类 ->
同一人片段音频合并后算一个 samoye 说话人向量 ->
build_frame_spk(groups=...) 逐帧注入 svc_infer_multi。

--tempo 1 (节奏修正): 输出时间轴 = 参考时间轴。f0 直接用参考音频的 f0;
被搬动的是**用户的 whisper/hubert 帧特征**(按 ts_map 逆映射内插到参考
时间轴), 逐帧音色张量同样按逆映射重排。输出时长 = 参考时长。

供 pitchfix_service --multispk 调用(需 venv: /home/xiaoyu/venvs/spk,
speechbrain/sklearn 已装, HF 走镜像)。
"""
import os
os.environ.setdefault('HF_ENDPOINT', 'https://hf-mirror.com')
os.environ.setdefault('HF_HUB_DOWNLOAD_TIMEOUT', '60')
os.environ.setdefault('HF_HUB_ETAG_TIMEOUT', '60')
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch

ROOT = Path(os.environ.get('PITCHFIX_ROOT', '/data/code/PythonProjects/pitchfix'))
WEIGHT = ROOT / 'weight_init'
SAMOYE = '/data/code/PythonProjects/DiffPitcher/samoye'
MSPK_DIR = Path('/home/xiaoyu/softf0_test')   # multispk.py / run_soft_f0.py / ecapa 缓存
sys.path.insert(0, str(WEIGHT))
sys.path.insert(0, str(MSPK_DIR))
sys.path.insert(0, str(SAMOYE))
sys.path.insert(0, SAMOYE)

import multispk  # noqa: E402
import run_soft_f0 as rf  # noqa: E402  (extract_ppg/extract_vec/load_svc)
from tempo_warp import build_inverse_map, warp_features, warp_frame_tensor  # noqa: E402
from octave_align import octave_shift_l1, scale_f0  # noqa: E402

ECAPA_CACHE = MSPK_DIR / 'models' / 'ecapa'
MAX_SPK_WAV_S = 90.0


# ---------------------------------------------------------------- speechbrain 兼容
def _sb_compat():
    import huggingface_hub
    def _dl(*a, **kw):
        kw.pop('use_auth_token', None)
        return huggingface_hub.__dict__['_orig'](*a, **kw)
    huggingface_hub.__dict__['_orig'] = huggingface_hub.hf_hub_download
    huggingface_hub.hf_hub_download = _dl
    try:
        import speechbrain.utils.fetching as f
        f.hf_hub_download = _dl
    except Exception:
        pass


class Ecapa:
    def __init__(self, device):
        from speechbrain.pretrained import EncoderClassifier
        self.dev = device
        self.clf = EncoderClassifier.from_hparams(
            source='speechbrain/spkrec-ecapa-voxceleb',
            savedir=str(ECAPA_CACHE), run_opts={'device': device})

    def embed(self, wav16k):
        sig = torch.from_numpy(wav16k).unsqueeze(0).to(self.dev)
        with torch.no_grad():
            e = self.clf.encode_batch(sig)
        return e[0, 0].cpu().numpy()


# ---------------------------------------------------------------- 聚类与合并
def cluster_n(embs, n_spk):
    """强制聚成 n_spk 类; 段数不足时取 min(n_spk, n)。"""
    from sklearn.cluster import AgglomerativeClustering
    X = embs / (np.linalg.norm(embs, axis=1, keepdims=True) + 1e-9)
    n = len(X)
    k = min(int(n_spk), n)
    if k <= 1:
        return {0: list(range(n))}
    km = AgglomerativeClustering(n_clusters=k, metric='cosine',
                                 linkage='average')
    labels = km.fit_predict(X)
    groups = {}
    for i, lb in enumerate(labels):
        groups.setdefault(int(lb), []).append(i)
    return groups


def merged_spk_wav(audio, sr, segs, ridx):
    """一个说话人的各段按时间顺序拼接(段间 0.1s 静音), 超长截断。"""
    parts = [audio[int(segs[r][0] * sr):int(segs[r][1] * sr)] for r in ridx]
    parts = [p for p in parts if len(p) > 0]
    if not parts:
        return audio[: int(sr)]
    gap = np.zeros(int(0.1 * sr), np.float32)
    joined = parts[0]
    for p in parts[1:]:
        joined = np.concatenate([joined, gap, p])
    return joined[: int(MAX_SPK_WAV_S * sr)]


def extract_f0_pd(audio, device):
    """crepe full, 50Hz -> 100Hz(重复+均值平滑), 与原版 extract_pitch 同口径。"""
    import crepe
    a = torch.tensor(np.copy(audio))[None]
    a = a + torch.randn_like(a) * 0.001
    pitch, pd = crepe.predict(a, 16000, 320, 50, 1000, 'full', batch_size=512,
                              device=device, return_periodicity=True)
    pitch = torch.from_numpy(np.repeat(pitch.cpu().numpy(), 2, -1))
    pitch = crepe.filter.mean(pitch, 5)
    pd = torch.from_numpy(np.repeat(pd.cpu().numpy(), 2, -1))
    pd = crepe.filter.mean(pd, 5)
    return pitch.squeeze(0).numpy().astype(np.float32), \
        pd.squeeze(0).numpy().astype(np.float32)


def extract_f0_by_mode(audio, device, mode):
    """f0 @100Hz; mode=hybrid 时 crepe 为主曲线, rmvpe 判整八度平移。

    hybrid 只换曲线来源, periodicity 仍用 crepe 的(调用方不用)。
    返回 (f0, stats_or_None)。
    """
    if mode != 'hybrid':
        return extract_f0_pd(audio, device)[0], None
    import hybrid_f0 as hy
    f_crepe, per = hy.crepe_f0(audio, device=str(device))
    f_rmvpe = hy.rmvpe_f0(audio, device=str(device))
    f0, _k, stats = hy.track_simple(f_crepe, f_rmvpe)
    return f0, stats


# ---------------------------------------------------------------- 主流程
def main():
    p = argparse.ArgumentParser()
    p.add_argument('--work-dir', required=True)
    p.add_argument('--map-file', default='ts_map_gated.npy')
    p.add_argument('--gpu', type=int, default=0)
    p.add_argument('--n-spk', type=int, default=3)
    p.add_argument('--spk-seconds', type=float, default=30.0,
                   help='兼容参数(单人版遗留), 多人版忽略')
    p.add_argument('--tempo', type=int, default=0,
                   help='1=节奏修正: 用参考 f0 + 把用户的 whisper/hubert '
                        '按逆映射搬到参考时间轴')
    p.add_argument('--octave', type=int, default=0,
                   help='1=八度对齐: softdtw 之后, 按 ts_map 逐帧配对双方 f0'
                        '(静音不计入), 取 L1 最小的整八度平移, f0 乘 2^k')
    p.add_argument('--f0-mode', default='crepe',
                   choices=('crepe', 'rmvpe', 'hybrid'),
                   help='f0 提取器: crepe=默认; hybrid=crepe 为主曲线, '
                        'rmvpe 判整八度(超一个八度才平移)')
    args = p.parse_args()
    tempo = bool(args.tempo)
    octave_on = bool(args.octave)
    t0 = time.time()
    device = f'cuda:{args.gpu}'
    torch.cuda.set_device(args.gpu)
    work = Path(args.work_dir)

    stem = json.loads((work / 'pair_meta.json').read_text(encoding='utf-8'))['stem']
    import soundfile as sf
    import librosa

    def load16(path):
        y, sr = sf.read(str(path), dtype='float32')
        if y.ndim > 1:
            y = y.mean(axis=1)
        if sr != 16000:
            y = librosa.resample(y.astype(np.float32), orig_sr=sr,
                                 target_sr=16000)
        return y.astype(np.float32)

    audio = load16(work / 'target_input.wav')
    ref_audio = load16(work / 'reference_input.wav')
    sr = 16000
    dur = len(audio) / sr

    # f0: tempo 模式不需要用户 f0(输出 f0 直接取参考), 省 crepe
    f0_t = None
    f0s_user = None
    if not tempo:
        f0_t, f0s_user = extract_f0_by_mode(audio, device, args.f0_mode)
    f0_r, f0s_ref = extract_f0_by_mode(ref_audio, device, args.f0_mode)
    n_user = len(f0_t) if f0_t is not None else int(dur * 100)
    if n_user == 0 or len(f0_r) == 0:
        raise ValueError('empty pitch track')

    amap = np.load(work / args.map_file).astype(np.int64)
    if tempo:
        # ---- 节奏修正: 输出时间轴 = 参考时间轴, f0 = 参考 f0 ----
        feat_ref = np.load(work / 'reference_feature.npy')
        n_ref25 = int(feat_ref.shape[0])
        inv, env25, j_lo, j_hi = build_inverse_map(amap, n_user // 4, n_ref25)
        n_out = int(len(inv) * 4)
        f0_out = np.zeros(n_out, dtype=np.float32)
        take = min(n_out, len(f0_r))
        f0_out[:take] = f0_r[:take]
        # 用户那边完全没覆盖的参考帧(门控剔除/用户录音过短) -> 静音
        env = np.zeros(n_out, dtype=np.float32)
        env[:min(n_out, 4 * len(env25))] = \
            np.repeat(env25, 4)[:min(n_out, 4 * len(env25))]
        f0_out *= env
        n_over = int((f0_out > 0).sum())
        extra = {'tempo_mode': True, 'ref_frames': int(n_ref25),
                 'ref_span_frames': [j_lo, j_hi], 'out_frames': int(n_out)}
    else:
        # f0 替换 (25->100Hz, 与 samoye_resynth_refined 相同, 支持 -1)
        i = np.arange(n_user)
        t = np.clip(i // 4, 0, len(amap) - 1)
        j = np.clip(amap[t] * 4 + (i % 4), 0, len(f0_r) - 1)
        ref_vals = f0_r[j]
        covered = ((i // 4) < len(amap)) & (amap[t] >= 0)
        voiced_ref = ref_vals > 0
        f0_out = f0_t.copy()
        f0_out[covered & voiced_ref] = ref_vals[covered & voiced_ref]
        n_over = int((covered & voiced_ref).sum())
        extra = {'tempo_mode': False}

    oct_stats = None
    if octave_on:
        # ---- 八度对齐(softdtw 之后): ts_map 已把时间对齐, 逐帧配对双方
        # f0(静音/门控剔除不计入), 取 L1 最小的整八度平移, f0 乘 2^k ----
        # tempo 模式没有用户 f0, 这里补一次(仅对齐用, 不改输出长度)
        f0_pair_user = f0_t
        if f0_pair_user is None:
            f0_pair_user, _ = extract_f0_by_mode(audio, device, args.f0_mode)
        k, oct_stats = octave_shift_l1(f0_pair_user, f0_r, amap, max_k=2)
        f0_out = scale_f0(f0_out, k)
        oct_stats['mode'] = 'tempo' if tempo else 'default'
        extra['octave'] = oct_stats

    # 内容特征
    from whisper_svc.inference import load_model as load_whisper
    from hubert.inference import load_model as load_hubert
    from omegaconf import OmegaConf
    wm = load_whisper(f'{SAMOYE}/whisper_pretrain/large-v2.pt', device)
    hm = load_hubert(f'{SAMOYE}/hubert_pretrain/hubert-soft-0d54a1f4.pt', device)
    t16 = work / '_multispk_16k.wav'
    sf.write(str(t16), audio, 16000)
    ppg = rf.extract_ppg(wm, str(t16), device)
    vec = rf.extract_vec(hm, str(t16), device)
    del wm, hm
    torch.cuda.empty_cache()
    if tempo:
        # 把用户的 whisper/hubert 帧特征搬到参考时间轴(节奏修正核心)
        # extract_ppg/extract_vec 是 50Hz(hop 320), 逆映射网格 25Hz -> ratio 2
        ppg = warp_features(ppg, inv, fps_ratio=2)
        vec = warp_features(vec, inv, fps_ratio=2)
        # 合成时 pg2/vec2 = repeat(x,2) -> 4*len(inv) 与 f0_out 对齐

    hp = OmegaConf.load(f'{SAMOYE}/configs/sovits_spk_1700h.yaml')
    ckpt = f'{SAMOYE}/vits_pretrain/sovits_spk_1700h_0020.pt'
    if not Path(ckpt).exists():
        ckpt = f'{SAMOYE}/sovits_spk_1700h_0020.pt'
    model = rf.load_svc(ckpt, hp, device)
    multispk.patch_multispk()

    # 说话人识别
    _sb_compat()
    ecapa = Ecapa(device)
    segs = multispk.segment_voiced(audio, sr)
    seg_wavs = [audio[int(a * sr):int(b * sr)] for a, b in segs]
    if len(segs) == 0:
        segs = [(0.0, dur)]
        seg_wavs = [audio]
    embs = np.stack([ecapa.embed(w) for w in seg_wavs])
    groups = cluster_n(embs, args.n_spk)
    seg_group = [None] * len(segs)
    for gid, ridx in groups.items():
        for r in ridx:
            seg_group[r] = gid
    spk_vecs = []
    for gid in sorted(groups.keys()):
        mw = merged_spk_wav(audio, sr, segs, groups[gid])
        p = work / f'_multispk_spk{gid}.wav'
        sf.write(str(p), mw, 16000)
        with torch.no_grad():
            v = model.spk_encoder_helper.forward([str(p)], infer=True)
        spk_vecs.append(v.float().cpu().numpy().reshape(-1))
    spk_vecs = np.stack(spk_vecs)

    # 合成
    g_frames = multispk.build_frame_spk(segs, spk_vecs, len(f0_out),
                                        groups=groups)
    if tempo:
        # 逐帧音色张量也从用户时间轴重排到参考时间轴
        g_frames = warp_frame_tensor(torch.from_numpy(g_frames), inv).numpy()
    pit = torch.FloatTensor(f0_out)
    ppg2 = torch.FloatTensor(np.repeat(ppg, 2, 0))
    vec2 = torch.FloatTensor(np.repeat(vec, 2, 0))
    out = multispk.svc_infer_multi(model, torch.from_numpy(g_frames),
                                   pit, ppg2, vec2, hp, device)
    out = np.clip(out, -1, 1)
    sr_out = int(hp.data.sampling_rate)
    dst = work / f'{stem}_samoye_refined.wav'
    sf.write(str(dst), (out * 32767).astype(np.int16), sr_out)

    stats = {
        'stem': stem, 'output': str(dst), 'sr': sr_out,
        'seconds': round(len(out) / sr_out, 1),
        'multispk': True, 'n_spk': int(args.n_spk),
        'n_seg': len(segs),
        'groups': {f'spk{g}': groups[g] for g in sorted(groups)},
        'f0_frames_total': int(len(f0_out)),
        'f0_frames_overwritten': n_over,
        'f0_overwrite_fraction': round(n_over / max(len(f0_out), 1), 3),
        'wall_seconds': round(time.time() - t0, 1),
        'f0_mode': args.f0_mode,
        **extra,
    }
    if f0s_ref is not None:
        stats['f0_extractor_ref'] = f0s_ref
    if f0s_user is not None:
        stats['f0_extractor_user'] = f0s_user
    if oct_stats is not None:
        stats['octave'] = oct_stats
    (work / 'multispk_stats.json').write_text(
        json.dumps(stats, ensure_ascii=False, indent=2) + '\n',
        encoding='utf-8')
    print(json.dumps({'ok': True, **stats}, ensure_ascii=False), flush=True)


if __name__ == '__main__':
    main()
