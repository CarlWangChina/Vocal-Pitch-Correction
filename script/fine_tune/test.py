#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fine_tune 微调测试脚本：生成完整音频并保存。

按一份「检查单」（checklist.yaml）逐项测试。每个 item 指定结构音频 / 音色音频 / 目标音频 /
歌词 / 输出音频路径，脚本做两级处理：

    阶段一（默认，无 GPU）：文件存在性 + ffmpeg 可解码性 + 歌词解析 + 片段数统计。
    阶段二（--with-model）：加载 VAE + DiT（可带 LoRA adapter），用结构音频当 cover 源、
        音色当参考、全曲歌词 + 全局 prompt 当条件，跑完整 flow-matching 采样，VAE 解码出
        完整音频，保存到 item 的 output 路径。

用法：

    python test.py --checklist checklist.yaml
    python test.py --checklist checklist.yaml --decode
    python test.py --checklist checklist.yaml --with-model --seed 42

结果：音频写到 item 的 output（扩展名决定格式 wav/flac/mp3，缺省 .wav）；结果 JSON 写到
output 同路径（扩展名换成 .json）。汇总写到 --summary（默认 checklist 同目录 test_summary.json）。
"""

from __future__ import annotations

import argparse
import json
import subprocess
import sys
import time
from pathlib import Path
from typing import Any, Dict, List, Optional, Tuple

import torch
import torch.nn.functional as F
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import (  # noqa: E402
    resolve_dtype,
    parse_ksc,
    encode_audio_to_latents,
    _load_audio_stereo,
    _resolve,
    load_config,
    TARGET_SR,
)

FRAMES_PER_SEC = 25
AUDIO_FIELDS = ["structure_audio", "timbre_audio", "target_audio"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="fine_tune 微调测试：生成完整音频")
    p.add_argument("--checklist", required=True, help="检查单 YAML 路径")
    p.add_argument("--decode", action="store_true", help="阶段一额外用 ffmpeg 解码音频验证可解码性")
    p.add_argument("--with-model", action="store_true", help="加载 VAE + DiT（+adapter）生成完整音频")
    p.add_argument("--seed", type=int, default=42, help="采样随机种子（默认 42）")
    p.add_argument("--steps", type=int, default=None, help="采样步数（默认 None=用 shift 的 8 步调度）")
    p.add_argument("--shift", type=float, default=3.0, help="flow-matching 时间表 shift（默认 3.0）")
    p.add_argument("--duration", type=float, default=None, help="生成长度上限（秒，默认=结构音频全长）")
    p.add_argument("--device", default=None, help="设备（默认 cuda:0，无 GPU 时 cpu）")
    p.add_argument("--summary", default=None, help="汇总结果 JSON 路径（默认 checklist 同目录 test_summary.json）")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 阶段一：数据管线检查（文件存在性 + 可解码性 + 歌词解析）
# ---------------------------------------------------------------------------


def check_item(
    item: Dict[str, Any],
    base: str,
    max_duration: float,
    min_seconds: float,
    skip_instrumental: bool,
    do_decode: bool,
) -> Dict[str, Any]:
    r: Dict[str, Any] = {"name": item.get("name", "?"), "status": "ok", "errors": [], "audios": {}, "lyric": {}}

    for field in AUDIO_FIELDS:
        rel = item.get(field)
        if not rel:
            r["errors"].append(f"缺少 {field}")
            continue
        p = _resolve(base, str(rel))
        if not p.is_file():
            r["errors"].append(f"{field} 不存在: {p}")
            continue
        info: Dict[str, Any] = {"path": str(p)}
        if do_decode:
            try:
                a = _load_audio_stereo(str(p), max_duration)
                info["duration"] = round(a.shape[1] / TARGET_SR, 3)
                info["channels"] = a.shape[0]
                info["samples"] = a.shape[1]
            except Exception as e:  # noqa: BLE001
                r["errors"].append(f"{field} 解码失败: {e!r}")
        r["audios"][field] = info

    lrel = item.get("lyric")
    if not lrel:
        r["errors"].append("缺少 lyric")
    else:
        lp = _resolve(base, str(lrel))
        if not lp.is_file():
            r["errors"].append(f"lyric 不存在: {lp}")
        else:
            try:
                raw = parse_ksc(lp.read_text(encoding="utf-8", errors="replace"))
                target_dur = r["audios"].get("target_audio", {}).get("duration")
                valid: List[Dict[str, Any]] = []
                for s, e, txt in raw:
                    if skip_instrumental and (not txt or txt.strip().upper() == "MM"):
                        continue
                    if e - s < min_seconds:
                        continue
                    if target_dur is not None and s > target_dur:
                        r["errors"].append(f"歌词时间戳 {s:.2f}s 超出目标音频时长 {target_dur:.2f}s")
                    valid.append({"start": round(s, 3), "end": round(e, 3), "lyric": txt})
                r["lyric"] = {
                    "path": str(lp),
                    "raw_segments": len(raw),
                    "valid_segments": len(valid),
                    "segments": valid[:10],
                }
                if not valid:
                    r["errors"].append("无有效歌词片段（可能全部被 min_seconds / skip_instrumental 过滤）")
            except Exception as e:  # noqa: BLE001
                r["errors"].append(f"歌词解析失败: {e!r}")

    if r["errors"]:
        r["status"] = "fail"
    return r


# ---------------------------------------------------------------------------
# 阶段二：生成完整音频
# ---------------------------------------------------------------------------


def _full_lyrics_from_ksc(path: Path) -> str:
    """从 .ksc 拼出全曲歌词文本（按时间戳顺序，跳过间奏行）。"""
    text = path.read_text(encoding="utf-8", errors="replace")
    segs = parse_ksc(text)
    lines = [lyric for _, _, lyric in segs if lyric and lyric.strip().upper() != "MM"]
    return "\n".join(lines)


def _align_len(lat: torch.Tensor, T: int) -> torch.Tensor:
    """把 latent [L, 64] 截断/pad 到长度 T。"""
    if lat.shape[0] < T:
        return F.pad(lat, (0, 0, 0, T - lat.shape[0]))
    return lat[:T]


def _save_audio(wav: torch.Tensor, out_path: Path, sr: int) -> None:
    """保存 [2, S] float32 波形（峰值已归一化到 [-1,1]）。扩展名决定编码。"""
    import soundfile as sf

    fmt = out_path.suffix.lower().lstrip(".")
    if not fmt:
        fmt = "wav"
        out_path = out_path.with_suffix(".wav")
    samples = wav.cpu().numpy().T  # [S, 2]

    if fmt in ("wav", "flac"):
        sf.write(str(out_path), samples, sr)
    elif fmt == "mp3":
        tmp = out_path.with_suffix(".wav")
        sf.write(str(tmp), samples, sr)
        subprocess.run(
            ["ffmpeg", "-y", "-v", "error", "-i", str(tmp), "-c:a", "libmp3lame", "-q:a", "2", str(out_path)],
            check=True,
        )
        tmp.unlink(missing_ok=True)
    else:
        raise ValueError(f"不支持的输出格式: {fmt}")


def load_generation_stack(
    checkpoint: str,
    variant: str,
    precision: str,
    adapter: Optional[str],
    prompt: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple:
    """加载 DiT（可选 LoRA adapter）+ silence_latent + 文本条件。"""
    from acestep.training_v2.model_loader import (
        load_decoder_for_training,
        load_text_encoder,
        load_silence_latent,
    )
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text

    model = load_decoder_for_training(checkpoint, variant, device, precision)
    if adapter:
        from peft import PeftModel

        from acestep.training.lora_injection import _unwrap_decoder

        model.decoder = PeftModel.from_pretrained(_unwrap_decoder(model.decoder), adapter)
    model.eval()

    silence_latent = load_silence_latent(checkpoint, device, precision, variant=variant)
    silence_latent = silence_latent.to(device=device, dtype=dtype)

    tokenizer, text_encoder = load_text_encoder(checkpoint, device, precision)
    with torch.no_grad():
        text_hs, text_mask = encode_text(text_encoder, tokenizer, prompt, device, dtype)
    text_hs = text_hs.to(device=device, dtype=dtype)
    text_mask = text_mask.to(device=device, dtype=dtype)

    return model, silence_latent, tokenizer, text_encoder, text_hs, text_mask


def run_generate(
    item: Dict[str, Any],
    base: str,
    vae,
    stack: Tuple,
    device: str,
    dtype: torch.dtype,
    max_duration: float,
    seed: int,
    steps: Optional[int],
    shift: float,
    duration: Optional[float],
) -> Dict[str, Any]:
    """对单个 item 生成完整音频，返回波形 + 元信息。"""
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics

    model, silence_latent, tokenizer, text_encoder, text_hs, text_mask = stack

    # 结构音频（cover 源 / src_latents）+ 音色音频（refer）
    src = encode_audio_to_latents(vae, str(_resolve(base, item["structure_audio"])), max_duration, dtype)
    refer = encode_audio_to_latents(vae, str(_resolve(base, item["timbre_audio"])), max_duration, dtype)

    T = src.shape[0]
    if duration:
        T = min(T, int(round(duration * FRAMES_PER_SEC)))
    src = _align_len(src, T)

    # 全曲歌词
    lyric_path = _resolve(base, item["lyric"])
    full_lyrics = _full_lyrics_from_ksc(lyric_path)
    lyric_hs, lyric_mask = encode_lyrics(text_encoder, tokenizer, full_lyrics, device, dtype)
    lyric_hs = lyric_hs.to(device=device, dtype=dtype)
    lyric_mask = lyric_mask.to(device=device, dtype=dtype)

    # 打包 B=1 的条件
    src_b = src.unsqueeze(0).to(device=device, dtype=dtype)               # [1, T, 64]
    chunk_masks = torch.ones(1, T, 64, device=device, dtype=dtype)
    attn_mask = torch.ones(1, T, device=device, dtype=dtype)
    refer_b = refer.unsqueeze(0).to(device=device, dtype=dtype)           # [1, Lr, 64]
    refer_order = torch.zeros(1, device=device, dtype=torch.long)         # [1]
    is_covers = torch.ones(1, device=device, dtype=torch.long)            # cover 模式（与训练一致）

    with torch.no_grad():
        out = model.generate_audio(
            text_hidden_states=text_hs,
            text_attention_mask=text_mask,
            lyric_hidden_states=lyric_hs,
            lyric_attention_mask=lyric_mask,
            refer_audio_acoustic_hidden_states_packed=refer_b,
            refer_audio_order_mask=refer_order,
            src_latents=src_b,
            chunk_masks=chunk_masks,
            is_covers=is_covers,
            silence_latent=silence_latent,
            attention_mask=attn_mask,
            seed=seed,
            infer_steps=steps,
            shift=shift,
            infer_method="ode",
            sampler_mode="euler",
        )
    target_latents = out["target_latents"]  # [1, T, 64]

    # VAE 解码 [1, T, 64] -> [1, 2, S]
    latents_for_decode = target_latents.transpose(1, 2).contiguous().to(vae.dtype)  # [1, 64, T]
    with torch.inference_mode():
        dec = vae.decode(latents_for_decode)
        wav = dec.sample  # [1, 2, S]
    wav = wav.float().squeeze(0).cpu()  # [2, S]
    peak = wav.abs().max()
    if peak > 1.0:
        wav = wav / peak

    return {
        "wav": wav,
        "latent_frames": T,
        "audio_duration": round(wav.shape[1] / TARGET_SR, 3),
        "lyric_chars": len(full_lyrics),
        "time_costs": out.get("time_costs", {}),
        "seed": seed,
        "steps": steps,
        "shift": shift,
    }


# ---------------------------------------------------------------------------
# 主流程
# ---------------------------------------------------------------------------


def main() -> int:
    args = parse_args()
    cl = load_config(args.checklist)
    base = cl["_base"]

    model_cfg = cl.get("model", {})
    checkpoint = model_cfg.get("checkpoint")
    variant = model_cfg.get("variant", "turbo")
    precision = model_cfg.get("precision", "bf16")
    adapter = model_cfg.get("adapter")
    prompt = cl.get("prompt", "")

    slice_cfg = cl.get("slice", {})
    max_duration = float(slice_cfg.get("max_duration", 300.0))
    min_seconds = float(slice_cfg.get("min_seconds", 1.0))
    skip_instrumental = bool(slice_cfg.get("skip_instrumental", True))

    items = cl.get("items", [])
    if not items:
        print("错误：checklist 里没有 items", file=sys.stderr)
        return 1

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(precision)

    print("=" * 64)
    print(f"阶段一：数据管线检查（{len(items)} 项，decode={args.decode}）")
    print("=" * 64)
    results = [check_item(item, base, max_duration, min_seconds, skip_instrumental, args.decode) for item in items]

    if args.with_model:
        if not checkpoint:
            print("错误：--with-model 需要 model.checkpoint", file=sys.stderr)
            return 1
        if not prompt:
            print("错误：--with-model 需要 checklist 里的 prompt", file=sys.stderr)
            return 1

        print("=" * 64)
        print(f"阶段二：生成完整音频（checkpoint={checkpoint}, adapter={adapter or '无（基础模型）'}）")
        print("=" * 64)

        from acestep.training_v2.model_loader import load_vae

        print(f"加载 VAE（device={device}）...")
        vae = load_vae(checkpoint, device, precision)
        print("加载 DiT + 文本编码器 + silence_latent ...")
        stack = load_generation_stack(checkpoint, variant, precision, adapter, prompt, device, dtype)

        for item, r in zip(items, results):
            t0 = time.time()
            try:
                gen = run_generate(
                    item, base, vae, stack, device, dtype,
                    max_duration, args.seed, args.steps, args.shift, args.duration,
                )
                gen["elapsed"] = round(time.time() - t0, 1)
                wav = gen.pop("wav")
                r["generate"] = gen

                out_rel = item.get("output")
                if out_rel:
                    out_path = _resolve(base, str(out_rel))
                    out_path.parent.mkdir(parents=True, exist_ok=True)
                    _save_audio(wav, out_path, TARGET_SR)
                    r["audio"] = {"path": str(out_path), "duration": gen["audio_duration"]}
                print(f"  [{r['name']}] {gen['audio_duration']}s 音频已生成（{gen['elapsed']}s, "
                      f"{gen['latent_frames']} 帧）")
            except Exception as e:  # noqa: BLE001
                r["errors"].append(f"生成异常: {e!r}")
                r["status"] = "fail"
                print(f"  [{r['name']}] 生成异常: {e!r}")

    # 写结果：每个 item 写 output.json（音频已在上一步写到 output）
    for item, r in zip(items, results):
        out_rel = item.get("output")
        if out_rel:
            out_path = _resolve(base, str(out_rel))
            if not out_path.suffix:
                out_path = out_path.with_suffix(".wav")
            out_path.parent.mkdir(parents=True, exist_ok=True)
            json_path = out_path.with_suffix(".json")
            json_path.write_text(json.dumps(r, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    summary_path = Path(args.summary) if args.summary else Path(args.checklist).resolve().parent / "test_summary.json"
    summary = {
        "checklist": str(Path(args.checklist).resolve()),
        "total": len(results),
        "passed": sum(1 for r in results if r["status"] == "ok"),
        "failed": sum(1 for r in results if r["status"] == "fail"),
        "results": results,
    }
    summary_path.write_text(json.dumps(summary, ensure_ascii=False, indent=2, default=str), encoding="utf-8")

    print("=" * 64)
    print(f"结果：{summary['passed']}/{summary['total']} 通过，汇总写入 {summary_path}")
    print("=" * 64)
    for r in results:
        mark = "OK" if r["status"] == "ok" else "FAIL"
        print(f"  [{mark}] {r['name']}: {len(r['errors'])} 个错误")
        for e in r["errors"]:
            print(f"        - {e}")

    return 0 if summary["failed"] == 0 else 1


if __name__ == "__main__":
    sys.exit(main())
