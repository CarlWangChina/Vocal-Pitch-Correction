#!/usr/bin/env python3
"""soft-f0 实验: 把 CREPE 的 360 维 pitch-class 分布直接注入 samoye SVC。

三种模式(同段音频、同内容特征、同 spk, 只变 f0 输入):
  base   : 流水线现状 = CREPE viterbi 解码的离散 f0 (复刻 compute_f0_sing)
  soft   : CREPE 分布的 top-K 峰值 -> 软 pitch embedding + 加权混合 NSF 谐波源
  oracle : pyin 提取的 f0 (上界对照)

自重建设定(不覆写参考 f0): 输出音高应复现输入音高, 八度错误帧上比较三种模式。
"""
import argparse
import json
import sys
import time
from pathlib import Path

import librosa
import numpy as np
import soundfile as sf
import torch

SAMOYE = '/data/code/PythonProjects/DiffPitcher/samoye'
sys.path.insert(0, SAMOYE)

import crepe  # noqa: E402
from omegaconf import OmegaConf  # noqa: E402
from vits.models import SynthesizerInfer  # noqa: E402
from vits.utils import f0_to_coarse  # noqa: E402


# --------------------------------------------------------------------------- #
def crepe_predict_replica(audio, device):
    """复刻 samoye pitch/inference.py::compute_f0_sing。"""
    a = torch.tensor(np.copy(audio))[None]
    a = a + torch.randn_like(a) * 0.001
    pitch = crepe.predict(a, 16000, 320, 50, 1000, 'full',
                          batch_size=512, device=device,
                          return_periodicity=False)
    pitch = torch.from_numpy(np.repeat(pitch.cpu().numpy(), 2, -1))
    pitch = crepe.filter.mean(pitch, 5)
    return pitch.squeeze(0).cpu().numpy().astype(np.float32)  # (T100,)


def crepe_activation(audio, device):
    """原始 sigmoid 激活 (1, 360, T50)。"""
    a = torch.tensor(np.copy(audio))[None]
    acts = []
    with torch.no_grad():
        for frames in crepe.core.preprocess(a, 16000, 320, 512, device, True):
            logits = crepe.core.infer(frames, 'full')
            acts.append(torch.sigmoid(logits))
    act = torch.cat(acts, 0)               # (T50, 360)
    return act.t()[None].float().cpu()     # (1, 360, T50)


def pyin_f0(audio):
    f0, vf, _ = librosa.pyin(audio.astype(np.float32), sr=16000, fmin=50,
                             fmax=1000, hop_length=160, frame_length=1024)
    return np.where(vf, f0, 0.0).astype(np.float32)


def topk_candidates(act, k=4):
    """act: (1,360,T50) sigmoid。返回 freqs (K,T100), weights (K,T100), voiced (T100)。"""
    import crepe.convert as conv
    probs = act[0]  # (360, T50)
    freq_all = conv.bins_to_frequency(torch.arange(360)).numpy().astype(np.float32)
    valid = (freq_all >= 50.0) & (freq_all <= 1000.0)
    P = probs.detach().numpy()
    P[~valid, :] = 0.0
    T = P.shape[1]
    freqs = np.zeros((k, T), np.float32)
    wts = np.zeros((k, T), np.float32)
    voiced = P.max(axis=0) > 0.1
    for t in range(T):
        col = P[:, t]
        if col.max() <= 0:
            continue
        # 局部峰值 (左右邻居都严格小于)
        pk = np.where((col[1:-1] > col[:-2]) & (col[1:-1] >= col[2:]))[0] + 1
        pk = pk[col[pk] > 0]
        if len(pk) == 0:
            pk = np.array([col.argmax()])
        top = pk[np.argsort(col[pk])[::-1][:k]]
        w = col[top]
        w = w / max(w.sum(), 1e-8)
        freqs[:len(top), t] = freq_all[top]
        wts[:len(top), t] = w
    # 50Hz -> 100Hz
    freqs = np.repeat(freqs, 2, axis=1)
    wts = np.repeat(wts, 2, axis=1) * 0.5
    voiced = np.repeat(voiced, 2)
    return freqs, wts, voiced


def extract_ppg(whisper_model, wav_path, device):
    from whisper_svc.audio import load_audio, log_mel_spectrogram
    audio = load_audio(wav_path)
    audln = audio.shape[0]
    out = []
    idx = 0
    while idx + 15 * 16000 < audln:
        short = audio[idx:idx + 15 * 16000]
        idx += 15 * 16000
        n = 15 * 16000 // 320
        mel = log_mel_spectrogram(short).to(device)
        if device != 'cpu':
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            p = whisper_model.encoder(mel.unsqueeze(0))
            out.extend(p.view(-1, p.shape[-1]).cpu().float().numpy()[:n])
    if idx < audln:
        short = audio[idx:audln]
        n = (audln - idx) // 320
        mel = log_mel_spectrogram(short).to(device)
        if device != 'cpu':
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            p = whisper_model.encoder(mel.unsqueeze(0))
            out.extend(p.view(-1, p.shape[-1]).cpu().float().numpy()[:n])
    return np.asarray(out, np.float32)  # (T50, 1024)


def extract_vec(hmodel, wav_path, device):
    audio, _ = librosa.load(wav_path, sr=16000)
    audln = len(audio)
    out = []
    idx = 0
    while idx + 20 * 16000 < audln:
        feats = torch.from_numpy(audio[idx:idx + 20 * 16000]).to(device)
        idx += 20 * 16000
        feats = feats[None, None, :]
        if device != 'cpu':
            feats = feats.half()
        with torch.no_grad():
            v = hmodel.units(feats)
            out.extend(v.view(-1, v.shape[-1]).cpu().float().numpy())
    if idx < audln:
        feats = torch.from_numpy(audio[idx:audln]).to(device)[None, None, :]
        if device != 'cpu':
            feats = feats.half()
        with torch.no_grad():
            v = hmodel.units(feats)
            out.extend(v.view(-1, v.shape[-1]).cpu().float().numpy())
    return np.asarray(out, np.float32)  # (T50, 256)


def load_svc(ckpt, hp, device):
    model = SynthesizerInfer(hp.data.filter_length // 2 + 1,
                             hp.data.segment_size // hp.data.hop_length,
                             hp, 'inner')
    sd = torch.load(ckpt, map_location='cpu')['model_g']
    msd = model.state_dict()
    model.load_state_dict({k: sd.get(k, v) for k, v in msd.items()})
    model.eval().to(device)
    return model


def svc_infer_discrete(model, spk_path, pit, ppg, vec, hp, device):
    """复刻 svc_infer(离散 f0)。"""
    len_min = min(len(pit), len(ppg), len(vec))
    pit, ppg, vec = pit[:len_min], ppg[:len_min], vec[:len_min]
    with torch.no_grad():
        source = model.pitch2source(pit.unsqueeze(0).to(device))
        hop_size = hp.data.hop_length
        out_audio, out_index = [], 0
        while out_index < len_min:
            cut_s = 0 if out_index == 0 else out_index - 10
            cut_s_out = 0 if out_index == 0 else 10 * hop_size
            if out_index + 2510 > len_min:
                cut_e, cut_e_out = len_min, -1
            else:
                cut_e, cut_e_out = out_index + 2510, -10 * hop_size
            sub_ppg = ppg[cut_s:cut_e].unsqueeze(0).to(device)
            sub_vec = vec[cut_s:cut_e].unsqueeze(0).to(device)
            sub_pit = pit[cut_s:cut_e].unsqueeze(0).to(device)
            sub_len = torch.LongTensor([cut_e - cut_s]).to(device)
            sub_har = source[:, :, cut_s * hop_size:cut_e * hop_size].to(device)
            sub_out = model.inference(sub_ppg, sub_vec, sub_pit,
                                      [str(spk_path)], sub_len, sub_har)
            out_audio.extend(sub_out[0, 0].cpu().numpy()[cut_s_out:cut_e_out])
            out_index += 2500
        return np.asarray(out_audio)


def svc_infer_soft(model, spk, freqs, wts, voiced, hist, ppg, vec, hp, device):
    """soft-f0: 软 pitch embedding + 加权混合 NSF 源。spk 已是 (1,256) 向量。"""
    from vits import commons
    len_min = min(2 * len(ppg), 2 * len(vec), hist.shape[0])
    ppg2 = torch.from_numpy(np.repeat(ppg, 2, 0))[:len_min]
    vec2 = torch.from_numpy(np.repeat(vec, 2, 0))[:len_min]
    freqs, wts, voiced, hist = (freqs[:, :len_min], wts[:, :len_min],
                                voiced[:len_min], hist[:len_min])
    spk = spk.to(device)
    with torch.no_grad():
        hop_size = hp.data.hop_length
        out_audio, out_index = [], 0
        while out_index < len_min:
            cut_s = 0 if out_index == 0 else out_index - 10
            cut_s_out = 0 if out_index == 0 else 10 * hop_size
            if out_index + 2510 > len_min:
                cut_e, cut_e_out = len_min, -1
            else:
                cut_e, cut_e_out = out_index + 2510, -10 * hop_size
            sub_ppg = ppg2[cut_s:cut_e].unsqueeze(0).to(device)
            sub_vec = vec2[cut_s:cut_e].unsqueeze(0).to(device)
            sub_len = torch.LongTensor([cut_e - cut_s]).to(device)
            # 加权混合谐波源
            src = None
            for k in range(freqs.shape[0]):
                fk = torch.from_numpy(freqs[k, cut_s:cut_e])[None].to(device)
                wk = torch.from_numpy(wts[k, cut_s:cut_e])[None, None].to(device)
                sk = model.pitch2source(fk)                    # (1,1,T'*hop)
                wk = wk.repeat_interleave(hop_size, dim=2)     # 逐样本展开
                src = sk * wk if src is None else src + sk * wk
            sub_har = src[:, :, : (cut_e - cut_s) * hop_size].to(device)
            # 软 pitch embedding
            sub_hist = torch.from_numpy(hist[cut_s:cut_e]).to(device)  # (T,256)
            xt = sub_ppg.transpose(1, -1)                              # (1,D,T)
            x_mask = torch.unsqueeze(commons.sequence_mask(
                sub_len, xt.size(2)), 1).to(device)
            x = model.enc_p.pre(xt) * x_mask
            v = model.enc_p.hub(sub_vec.transpose(1, -1)) * x_mask
            emb = (sub_hist @ model.enc_p.pit.weight).transpose(0, 1)[None]
            h = (x + v + emb) * x_mask
            h = model.enc_p.enc(h, x_mask)
            stats = model.enc_p.proj(h) * x_mask
            m, logs = torch.split(stats, model.enc_p.out_channels, dim=1)
            z_p = (m + torch.randn_like(m) * torch.exp(logs)) * x_mask
            z, _ = model.flow(z_p, x_mask, g=spk, reverse=True)
            sub_out = model.dec.inference(spk, z * x_mask, sub_har)
            out_audio.extend(sub_out[0, 0].cpu().numpy()[cut_s_out:cut_e_out])
            out_index += 2500
        return np.asarray(out_audio)


def main():
    p = argparse.ArgumentParser()
    p.add_argument('--input', required=True)
    p.add_argument('--t0', type=float, required=True)
    p.add_argument('--t1', type=float, required=True)
    p.add_argument('--mode', choices=['base', 'soft', 'oracle'], required=True)
    p.add_argument('--gpu', type=int, default=7)
    p.add_argument('--topk', type=int, default=4)
    p.add_argument('--out', required=True)
    args = p.parse_args()
    t0 = time.time()
    device = f'cuda:{args.gpu}'
    torch.cuda.set_device(args.gpu)
    work = Path(args.out).parent / f"work_{Path(args.out).stem}"
    work.mkdir(parents=True, exist_ok=True)

    audio, _ = librosa.load(args.input, sr=16000, offset=args.t0,
                            duration=args.t1 - args.t0)
    seg = work / 'seg.wav'
    sf.write(str(seg), audio, 16000)

    # ---- f0 三件套 ----
    f0_crepe = crepe_predict_replica(audio, device)
    f0_pyin = pyin_f0(audio)
    np.savez(work / 'f0_inputs.npz', crepe=f0_crepe, pyin=f0_pyin)
    print('f0 done', len(f0_crepe), len(f0_pyin), flush=True)

    # ---- 内容特征 ----
    from whisper_svc.inference import load_model as load_whisper
    from hubert.inference import load_model as load_hubert
    wm = load_whisper(f'{SAMOYE}/whisper_pretrain/large-v2.pt', device)
    hm = load_hubert(f'{SAMOYE}/hubert_pretrain/hubert-soft-0d54a1f4.pt', device)
    ppg = extract_ppg(wm, str(seg), device)
    vec = extract_vec(hm, str(seg), device)
    del wm, hm
    torch.cuda.empty_cache()
    print('feat done', ppg.shape, vec.shape, flush=True)

    # ---- 模型与 spk ----
    hp = OmegaConf.load(f'{SAMOYE}/configs/sovits_spk_1700h.yaml')
    ckpt = f'{SAMOYE}/vits_pretrain/sovits_spk_1700h_0020.pt'
    if not Path(ckpt).exists():
        ckpt = f'{SAMOYE}/sovits_spk_1700h_0020.pt'
    model = load_svc(ckpt, hp, device)
    spk_path = work / '_spk.wav'
    sf.write(str(spk_path), audio[:30 * 16000], 16000)
    spk = model.spk_encoder_helper.forward([str(spk_path)], infer=True)

    # ---- 合成 ----
    if args.mode in ('base', 'oracle'):
        pit = torch.FloatTensor(f0_crepe if args.mode == 'base' else f0_pyin)
        out = svc_infer_discrete(model, spk_path, pit,
                                 torch.FloatTensor(np.repeat(ppg, 2, 0)),
                                 torch.FloatTensor(np.repeat(vec, 2, 0)),
                                 hp, device)
    else:
        act = crepe_activation(audio, device)          # (1,360,T50)
        freqs, wts, voiced = topk_candidates(act, args.topk)
        import crepe.convert as conv
        coarse_of_bin = f0_to_coarse(torch.from_numpy(
            conv.bins_to_frequency(torch.arange(360)).numpy().astype(np.float32)
        )).numpy()                                    # (360,)
        P = act[0].detach().numpy()
        P[(conv.bins_to_frequency(torch.arange(360)).numpy() < 50) |
          (conv.bins_to_frequency(torch.arange(360)).numpy() > 1000), :] = 0.0
        T = min(P.shape[1] * 2, len(audio) // 160)
        hist = np.zeros((T, 256), np.float32)
        for t in range(T):
            s50 = P[:, t // 2]
            if s50.max() <= 0:
                hist[t, 1] = 1.0        # 无声: 等价 f0=0 -> coarse bin 1
                continue
            np.add.at(hist[t], coarse_of_bin, s50 / max(s50.sum(), 1e-8))
        np.savez(work / 'soft_inputs.npz', freqs=freqs, wts=wts, voiced=voiced,
                 hist=hist)
        out = svc_infer_soft(model, spk, freqs, wts, voiced, hist,
                             ppg, vec, hp, device)

    out = np.clip(out, -1, 1)
    sr = int(hp.data.sampling_rate)
    dst = Path(args.out)
    sf.write(str(dst), (out * 32767).astype(np.int16), sr)
    info = {'mode': args.mode, 'input': Path(args.input).stem,
            't0': args.t0, 't1': args.t1, 'sr': sr,
            'seconds': round(len(out) / sr, 1),
            'wall_seconds': round(time.time() - t0, 1)}
    (work / 'info.json').write_text(json.dumps(info, ensure_ascii=False, indent=2))
    print(json.dumps({'ok': True, **info}), flush=True)


if __name__ == '__main__':
    main()
