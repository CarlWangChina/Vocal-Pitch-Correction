#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""
批量音色转换脚本 (samoye / whisper-vits-svc)

功能:
  1. 遍历 <input_dir> 下所有音频, 每个音频作为"内容源"(content source)。
  2. 对每个内容源, 随机选取 n 个"其他"音频作为参考音色(reference timbre)。
  3. 用 samoye 模型把内容源按参考音色的嗓音重新合成。
  4. 输出到 <output_dir>/<内容源名称>/<参考音色名称>.m4a。

性能要点:
  whisper / hubert / svc(含内嵌说话人编码器) 模型只在启动时加载一次并常驻显存,
  后续每个文件仅做特征提取 + 前向推理, 不重复加载模型。

用法示例:
  python audio_convert.py --n 3 --gpu 0
"""

import argparse
import logging
import os
import random
import shutil
import subprocess
import sys
import tempfile
import time
from pathlib import Path

import numpy as np


# --------------------------------------------------------------------------- #
# m4a 快速解码补丁
# --------------------------------------------------------------------------- #
# samoye 的 whisper/hubert/pitch 三处都调用 librosa.load()。librosa 对 m4a/aac
# (soundfile 不认的格式) 会回退到 audioread, 实测 **3.975s / 10 秒音频**, 而
# ffmpeg 管道解码只要 **0.203s —— 20 倍差距**。语料全是 m4a, 每个文件白烧 ~4 秒,
# 是 timeshift_svc 单文件 6.5s 的主因。
#
# 修法: 只给"soundfile 读不了"的格式装 ffmpeg 快路径, 其余(有损/无损 wav/flac/mp3)
# 原样委派给 librosa —— 保证行为不变, 只把慢路径换掉。
# 必须在 import 那些推理模块**之前**打补丁(它们 import librosa 后即调用)。
def _install_librosa_fast_path(ffmpeg_bin="ffmpeg", ffprobe_bin="ffprobe"):
    import subprocess
    import librosa
    import soundfile as sf

    if getattr(librosa.load, "_ffmpeg_fastpath", False):
        return
    _orig_load = librosa.load

    def _load(path, *a, **kw):
        try:
            sf.info(str(path))
            sfile_ok = True
        except Exception:
            sfile_ok = False
        if sfile_ok:
            # librosa 原生就能读 -> 行为完全不变
            return _orig_load(path, *a, **kw)

        sr = kw.pop("sr", None)
        if sr is None and a:
            sr = a[0]
            a = a[1:]
        mono = kw.pop("mono", True)
        offset = float(kw.pop("offset", 0.0) or 0.0)
        duration = kw.pop("duration", None)
        res_type = kw.pop("res_type", "soxr_hq")

        # 原生采样率: 据此决定要不要重采样(以及用哪个 orig_sr)
        native = None
        try:
            out = subprocess.run(
                [ffprobe_bin, "-v", "error", "-select_streams", "a:0",
                 "-show_entries", "stream=sample_rate", "-of", "csv=p=0", str(path)],
                capture_output=True, text=True, stdin=subprocess.DEVNULL, timeout=30)
            native = int(out.stdout.strip().split(",")[0])
        except Exception:
            native = 22050
        target = native if sr is None else int(sr)

        # **按原生采样率解码**(不交给 ffmpeg 重采样), 再用 librosa.resample 统一重采样。
        # 实测: ffmpeg 自己重采样(SWR)与 librosa(soxr) 差 7.9e-03;
        # 而"原生解码 + librosa.resample"只差 2.0e-05(≈16bit 量化噪声底, -94dB),
        # 两者耗时相同(0.21s), 所以选后者 —— 保真度优先。
        cmd = [ffmpeg_bin, "-v", "error"]
        if offset:
            cmd += ["-ss", f"{offset:.6f}"]
        cmd += ["-i", str(path), "-vn"]
        if duration:
            cmd += ["-t", str(float(duration))]
        if mono:
            cmd += ["-ac", "1"]
        cmd += ["-f", "f32le", "-acodec", "pcm_f32le", "-"]
        p = subprocess.run(cmd, capture_output=True, stdin=subprocess.DEVNULL)
        if p.returncode != 0:
            raise RuntimeError(
                f"ffmpeg 解码失败({path}): {p.stderr.decode(errors='replace')[-300:]}")
        y = np.frombuffer(p.stdout, dtype=np.float32).copy()
        if len(y) == 0:
            raise RuntimeError(f"ffmpeg 解码结果为空: {path}")
        if not mono:
            y = y.reshape(-1, 1)
        if target != native:
            y = librosa.resample(y, orig_sr=native, target_sr=target,
                                 res_type=res_type, axis=0 if y.ndim > 1 else -1)
        return y, target

    _load._ffmpeg_fastpath = True
    librosa.load = _load
    return True


_install_librosa_fast_path(ffmpeg_bin=os.environ.get("FFMPEG_BIN", "ffmpeg"),
                           ffprobe_bin=os.environ.get("FFPROBE_BIN", "ffprobe"))
import torch
from omegaconf import OmegaConf
from scipy.io.wavfile import write as write_wav

# --------------------------------------------------------------------------- #
# 路径与导入: 把 samoye 目录加入 sys.path, 才能 import 其内部子模块
# --------------------------------------------------------------------------- #
SAMOYE_DIR = os.environ.get("SAMOYE_DIR", str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/samoye")
if SAMOYE_DIR not in sys.path:
    sys.path.insert(0, SAMOYE_DIR)

from vits.models import SynthesizerInfer          # noqa: E402
from pitch import inference as pitch_inference    # noqa: E402
from hubert import inference as hubert_inference  # noqa: E402
from whisper_svc import inference as whisper_inference  # noqa: E402
from whisper_svc import audio as whisper_audio    # noqa: E402

log = logging.getLogger("audio_convert")

AUDIO_EXTS = {".mp3", ".wav", ".flac", ".m4a", ".ogg", ".aac", ".wma"}

# 全局设备, 启动时确定
DEVICE = None  # torch.device


# --------------------------------------------------------------------------- #
# svc 模型加载与推理 (复刻自 svc_inference.py, 检索部分固定为不检索的 DummyRetrieval,
# 从而避免对 faiss 的硬依赖)
# --------------------------------------------------------------------------- #
def load_svc_model(checkpoint_path, model):
    """从 checkpoint 加载 svc 模型权重, 复刻自 svc_inference.py::load_svc_model。"""
    assert os.path.isfile(checkpoint_path), f"svc checkpoint 不存在: {checkpoint_path}"
    checkpoint_dict = torch.load(checkpoint_path, map_location="cpu")
    saved_state_dict = checkpoint_dict["model_g"]
    state_dict = model.state_dict()
    new_state_dict = {}
    for k, v in state_dict.items():
        try:
            new_state_dict[k] = saved_state_dict[k]
        except Exception:
            log.warning("%s 不在 checkpoint 中, 使用初始化权重", k)
            new_state_dict[k] = v
    model.load_state_dict(new_state_dict)
    return model


def svc_infer(model, spk_wav_path, pit, ppg, vec, hp, device):
    """用参考音色(spk_wav_path)对内容特征(ppg/vec/pit)重新合成。

    复刻自 svc_inference.py::svc_infer; 检索部分固定为 DummyRetrieval(原样返回特征)。
    """
    len_pit = pit.size()[0]
    len_vec = vec.size()[0]
    len_ppg = ppg.size()[0]
    len_min = min(len_pit, len_vec)
    len_min = min(len_min, len_ppg)
    pit = pit[:len_min]
    vec = vec[:len_min, :]
    ppg = ppg[:len_min, :]

    with torch.no_grad():
        # 由 f0 生成谐波源(har source), 供 decoder 的 NSF 模块使用
        source = pit.unsqueeze(0).to(device)
        source = model.pitch2source(source)

        hop_size = hp.data.hop_length
        all_frame = len_min
        hop_frame = 10
        out_chunk = 2500  # 25 秒
        out_index = 0
        out_audio = []

        while out_index < all_frame:
            if out_index == 0:  # 起始帧
                cut_s = 0
                cut_s_out = 0
            else:
                cut_s = out_index - hop_frame
                cut_s_out = hop_frame * hop_size

            if out_index + out_chunk + hop_frame > all_frame:  # 结束帧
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
            sub_out = model.inference(sub_ppg, sub_vec, sub_pit, spk_wav_path, sub_len, sub_har)
            sub_out = sub_out[0, 0].data.cpu().detach().numpy()

            sub_out = sub_out[cut_s_out:cut_e_out]
            out_audio.extend(sub_out)
            out_index = out_index + out_chunk

        out_audio = np.asarray(out_audio)
    return out_audio


# --------------------------------------------------------------------------- #
# 常驻模型的特征提取 (不落盘, 直接返回 numpy 数组)
# --------------------------------------------------------------------------- #
def extract_ppg(whisper_model, wav_path):
    """提取 whisper 内容特征(ppg)。复刻 whisper_svc/inference.py::pred_ppg, 返回 [T, dim]。"""
    audio = whisper_audio.load_audio(wav_path)
    audln = audio.shape[0]
    ppg_a = []
    idx_s = 0
    chunk = 15 * 16000

    while (idx_s + chunk < audln):
        short = audio[idx_s: idx_s + chunk]
        idx_s += chunk
        ppgln = chunk // 320
        mel = whisper_audio.log_mel_spectrogram(short).to(DEVICE)
        if DEVICE.type != "cpu":
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            ppg = whisper_model.encoder(mel.unsqueeze(0))
            ppg = ppg.view(-1, ppg.shape[-1]).data.cpu().float().numpy()
            ppg = ppg[:ppgln, ]
            ppg_a.extend(ppg)

    if idx_s < audln:
        short = audio[idx_s: audln]
        ppgln = (audln - idx_s) // 320
        mel = whisper_audio.log_mel_spectrogram(short).to(DEVICE)
        if DEVICE.type != "cpu":
            mel = mel.half()
        with torch.no_grad():
            mel = mel + torch.randn_like(mel) * 0.1
            ppg = whisper_model.encoder(mel.unsqueeze(0))
            ppg = ppg.view(-1, ppg.shape[-1]).data.cpu().float().numpy()
            ppg = ppg[:ppgln, ]
            ppg_a.extend(ppg)

    return np.asarray(ppg_a, dtype=np.float32)


def extract_vec(hubert_model, wav_path):
    """提取 hubert 音色/韵律特征(vec)。复刻 hubert/inference.py::pred_vec, 返回 [T, dim]。"""
    audio = hubert_inference.load_audio(wav_path)
    audln = audio.shape[0]
    vec_a = []
    idx_s = 0
    chunk = 20 * 16000

    while (idx_s + chunk < audln):
        feats = audio[idx_s: idx_s + chunk]
        idx_s += chunk
        feats = torch.from_numpy(feats).to(DEVICE)
        feats = feats[None, None, :]
        if DEVICE.type != "cpu":
            feats = feats.half()
        with torch.no_grad():
            vec = hubert_model.units(feats)
            vec = vec.view(-1, vec.shape[-1]).data.cpu().float().numpy()
            vec_a.extend(vec)

    if idx_s < audln:
        feats = audio[idx_s: audln]
        feats = torch.from_numpy(feats).to(DEVICE)
        feats = feats[None, None, :]
        if DEVICE.type != "cpu":
            feats = feats.half()
        with torch.no_grad():
            vec = hubert_model.units(feats)
            vec = vec.view(-1, vec.shape[-1]).data.cpu().float().numpy()
            vec_a.extend(vec)

    return np.asarray(vec_a, dtype=np.float32)


def extract_pitch(wav_path):
    """提取 f0。复刻 pitch/inference.py::compute_f0_sing, 并按 save_csv_pitch/load_csv_pitch
    的往返做 int() 取整, 与 svc_inference.py 的 pit 一致。"""
    f0 = pitch_inference.compute_f0_sing(wav_path, str(DEVICE))
    return np.asarray([int(x) for x in f0], dtype=np.float32)


# --------------------------------------------------------------------------- #
# 模型加载 (常驻)
# --------------------------------------------------------------------------- #
def load_models(args):
    """加载 svc / whisper / hubert 模型, 全部常驻显存。"""
    log.info("加载 svc 配置: %s", args.config)
    hp = OmegaConf.load(args.config)

    log.info("构建并加载 svc 模型: %s", args.model)
    model = SynthesizerInfer(
        hp.data.filter_length // 2 + 1,
        hp.data.segment_size // hp.data.hop_length,
        hp,
        args.spk_encoder,
    )
    load_svc_model(args.model, model)
    model.eval()
    model.to(DEVICE)

    log.info("加载 whisper 模型: %s", args.whisper_ckpt)
    whisper_model = whisper_inference.load_model(args.whisper_ckpt, str(DEVICE))

    log.info("加载 hubert 模型: %s", args.hubert_ckpt)
    hubert_model = hubert_inference.load_model(args.hubert_ckpt, str(DEVICE))

    log.info("模型加载完成, device=%s", DEVICE)
    return {"hp": hp, "model": model, "whisper": whisper_model, "hubert": hubert_model}


# --------------------------------------------------------------------------- #
# 输出写盘: wav -> ffmpeg 转 m4a
# --------------------------------------------------------------------------- #
def resolve_ffmpeg(ffmpeg_arg):
    """按优先级定位可用的 ffmpeg: 显式参数 -> PATH -> imageio-ffmpeg 内置静态二进制。"""
    if ffmpeg_arg and shutil.which(ffmpeg_arg):
        return ffmpeg_arg
    if shutil.which("ffmpeg"):
        return "ffmpeg"
    try:
        import imageio_ffmpeg
        exe = imageio_ffmpeg.get_ffmpeg_exe()
        if exe and os.path.exists(exe):
            log.info("使用 imageio-ffmpeg 内置 ffmpeg: %s", exe)
            return exe
    except Exception:
        pass
    raise RuntimeError(
        "未找到 ffmpeg。请安装 ffmpeg 或用 pip install imageio-ffmpeg 提供内置二进制。"
    )


def run_ffmpeg(src_wav, dst_m4a, ffmpeg="ffmpeg"):
    cmd = [
        ffmpeg, "-y", "-i", src_wav,
        "-vn", "-c:a", "aac", "-b:a", "192k", str(dst_m4a),
    ]
    try:
        subprocess.run(cmd, check=True, capture_output=True, text=True,
                       encoding="utf-8", errors="replace")
    except FileNotFoundError:
        raise RuntimeError(f"ffmpeg 未找到, 请确认已安装并加入 PATH: {ffmpeg}")
    except subprocess.CalledProcessError as e:
        raise RuntimeError(f"ffmpeg 转换失败: {e.stderr.strip()[:500]}")


def synthesize_to_m4a(models, pit, ppg, vec, ref_path, out_path, tmp_dir, ffmpeg):
    out_audio = svc_infer(models["model"], [ref_path], pit, ppg, vec, models["hp"], DEVICE)

    out_path = Path(out_path)
    out_path.parent.mkdir(parents=True, exist_ok=True)

    fd, tmp_wav = tempfile.mkstemp(suffix=".wav", dir=tmp_dir)
    os.close(fd)
    try:
        pcm = np.clip(out_audio, -1.0, 1.0)
        pcm = (pcm * 32767.0).astype(np.int16)
        write_wav(tmp_wav, models["hp"].data.sampling_rate, pcm)
        # 原子落盘: ffmpeg 先写临时 m4a, 成功后 os.replace 顶替。
        # 否则中途被杀(kill/断电)会留下截断的 m4a, 而 skip-existing 会把它当"已完成"
        # 永久跳过 —— 长跑(数天/数十万分片)下这个窗口被踩中的概率不低。
        # 临时文件必须与目标**同设备**(os.replace 不支持跨设备), 所以放 tmp_dir 时
        # 若 tmp_dir 与 out_path 不同盘, 退回"同目录临时名"。这里优先用目标同目录。
        out_dir_ = out_path.parent
        tmp_m4a = out_dir_ / f".tmp.{os.getpid()}.{int(time.time()*1000)%1000000}.m4a"
        try:
            run_ffmpeg(tmp_wav, tmp_m4a, ffmpeg=ffmpeg)
            os.replace(tmp_m4a, out_path)
        finally:
            if os.path.exists(tmp_m4a):
                try:
                    os.remove(tmp_m4a)
                except OSError:
                    pass
    finally:
        if os.path.exists(tmp_wav):
            os.remove(tmp_wav)


def save_f0(f0, f0_dir, src_name):
    """把源文件的 f0 保存为 csv(格式同 pitch/inference.py::save_csv_pitch)。"""
    f0_dir.mkdir(parents=True, exist_ok=True)
    csv_path = f0_dir / f"{src_name}.csv"
    pitch_inference.save_csv_pitch(f0, str(csv_path))
    return csv_path


# --------------------------------------------------------------------------- #
# 工具
# --------------------------------------------------------------------------- #
def list_audio_files(directory):
    files = []
    for p in sorted(Path(directory).iterdir()):
        if p.is_file() and p.suffix.lower() in AUDIO_EXTS:
            files.append(p)
    return files


# --------------------------------------------------------------------------- #
# 主流程
# --------------------------------------------------------------------------- #
def main():
    global DEVICE

    parser = argparse.ArgumentParser(description="批量音色转换 (samoye)")
    parser.add_argument("--input-dir", type=str,
                        default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_ori",
                        help="内容源音频目录(同时也是参考音色池)")
    parser.add_argument("--ref-dir", type=str, default=None,
                        help="参考音色音频目录(默认与 --input-dir 相同)")
    parser.add_argument("--output-dir", type=str,
                        default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_svc",
                        help="输出根目录")
    parser.add_argument("--f0-dir", type=str,
                        default=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/data/audio_f0",
                        help="f0 csv 输出目录(同时用作'已处理'标记)")
    parser.add_argument("--n", type=int, default=3,
                        help="每个内容源随机选取的参考音色数量")
    parser.add_argument("--limit", type=int, default=None,
                        help="只处理前 N 个内容源(测试用, 默认全部)")
    parser.add_argument("--shard", type=int, default=0,
                        help="本进程负责的切片编号(0 起, 多卡时配合 --num-shards)")
    parser.add_argument("--num-shards", type=int, default=1,
                        help="总切片数(多卡时 = GPU 数量)")
    parser.add_argument("--seed", type=int, default=None, help="随机种子(可复现)")
    parser.add_argument("--gpu", type=int, default=0, help="使用的 GPU 编号")
    parser.add_argument("--config", type=str,
                        default=os.path.join(SAMOYE_DIR, "configs", "sovits_spk_1700h.yaml"))
    parser.add_argument("--model", type=str,
                        default=os.path.join(SAMOYE_DIR, "vits_pretrain", "sovits_spk_1700h_0020.pt"))
    parser.add_argument("--whisper-ckpt", type=str,
                        default=os.path.join(SAMOYE_DIR, "whisper_pretrain", "large-v2.pt"))
    parser.add_argument("--hubert-ckpt", type=str,
                        default=os.path.join(SAMOYE_DIR, "hubert_pretrain", "hubert-soft-0d54a1f4.pt"))
    parser.add_argument("--spk-encoder", type=str, default="inner")
    parser.add_argument("--skip-existing", action="store_true", default=True,
                        help="跳过已存在的输出文件(断点续跑)")
    parser.add_argument("--no-skip-existing", dest="skip_existing", action="store_false")
    parser.add_argument("--ffmpeg", type=str, default="ffmpeg", help="ffmpeg 可执行文件路径")
    args = parser.parse_args()

    logging.basicConfig(
        level=logging.INFO,
        format="%(asctime)s [%(levelname)s] %(message)s",
        datefmt="%H:%M:%S",
    )

    if not torch.cuda.is_available():
        raise RuntimeError("未检测到可用 GPU, samoye 推理需要 CUDA")
    DEVICE = torch.device(f"cuda:{args.gpu}")
    log.info("使用设备: %s", DEVICE)

    ffmpeg = resolve_ffmpeg(args.ffmpeg)
    log.info("ffmpeg: %s", ffmpeg)

    input_dir = Path(args.input_dir)
    ref_dir = Path(args.ref_dir) if args.ref_dir else input_dir
    output_dir = Path(args.output_dir)
    f0_dir = Path(args.f0_dir)

    all_files = list_audio_files(input_dir)
    if not all_files:
        raise RuntimeError(f"{input_dir} 下没有找到音频文件")
    ref_pool = list_audio_files(ref_dir)
    if not ref_pool:
        raise RuntimeError(f"{ref_dir} 下没有找到音频文件")

    # 多卡切分: 每个进程只处理自己那一份源文件(切片互不重叠, 可安全并行)
    if args.num_shards > 1:
        if not (0 <= args.shard < args.num_shards):
            raise RuntimeError(f"--shard {args.shard} 必须在 [0, {args.num_shards}) 内")
        all_files = all_files[args.shard::args.num_shards]
        if not all_files:
            raise RuntimeError(f"shard {args.shard} 没有分配到源文件")

    log.info("内容源数量: %d (shard %d/%d), 参考音色池数量: %d",
             len(all_files), args.shard, args.num_shards, len(ref_pool))

    models = load_models(args)
    tmp_dir = tempfile.mkdtemp(prefix="audio_convert_")

    rng = random.Random(args.seed)

    done = 0
    skipped = 0
    failed = 0
    total_refs = 0

    try:
        for src_idx, src in enumerate(all_files, 1):
            if args.limit and src_idx > args.limit:
                break
            src_name = src.stem
            src_dir = output_dir / src_name

            # 已有 f0 说明该源已处理过, 跳过
            f0_csv = f0_dir / f"{src_name}.csv"
            if f0_csv.exists():
                log.info("[%d/%d] %s 已有 f0, 跳过", src_idx, len(all_files), src_name)
                skipped += 1
                continue

            # 参考音色: 从池中排除内容源自身, 随机取 n 个
            candidates = [p for p in ref_pool if p.resolve() != src.resolve()]
            if not candidates:
                log.warning("[%d/%d] %s 无可用参考音色, 跳过", src_idx, len(all_files), src_name)
                continue
            refs = rng.sample(candidates, min(args.n, len(candidates)))
            total_refs += len(refs)

            # 对内容源只提取一次内容特征
            try:
                log.info("[%d/%d] 提取内容特征: %s", src_idx, len(all_files), src_name)
                ppg_raw = extract_ppg(models["whisper"], str(src))
                vec_raw = extract_vec(models["hubert"], str(src))
                f0 = extract_pitch(str(src))
                if ppg_raw.shape[0] == 0 or vec_raw.shape[0] == 0 or f0.shape[0] == 0:
                    log.warning("[%d/%d] %s 特征为空, 跳过", src_idx, len(all_files), src_name)
                    continue
                ppg = torch.FloatTensor(np.repeat(ppg_raw, 2, 0))
                vec = torch.FloatTensor(np.repeat(vec_raw, 2, 0))
                pit = torch.FloatTensor(f0)
            except Exception as e:
                log.exception("[%d/%d] %s 特征提取失败: %s", src_idx, len(all_files), src_name, e)
                failed += 1
                continue

            src_ok = True
            for ref in refs:
                ref_name = ref.stem
                out_path = src_dir / f"{ref_name}.m4a"
                if args.skip_existing and out_path.exists():
                    skipped += 1
                    continue
                try:
                    synthesize_to_m4a(models, pit, ppg, vec, str(ref), out_path, tmp_dir, ffmpeg)
                    done += 1
                    log.info("[%d/%d] %s -> %s 完成", src_idx, len(all_files), src_name, ref_name)
                except Exception as e:
                    failed += 1
                    src_ok = False
                    log.exception("[%d/%d] %s -> %s 失败: %s",
                                  src_idx, len(all_files), src_name, ref_name, e)

            # 该源全部参考都成功才写 f0, 作为"已处理"标记(供下次跳过)
            if src_ok:
                save_f0(f0, f0_dir, src_name)
                log.info("[%d/%d] %s 已保存 f0", src_idx, len(all_files), src_name)
    finally:
        import shutil
        shutil.rmtree(tmp_dir, ignore_errors=True)

    log.info("完成: 生成 %d, 跳过 %d, 失败 %d, 参考音色总计 %d", done, skipped, failed, total_refs)


if __name__ == "__main__":
    main()
