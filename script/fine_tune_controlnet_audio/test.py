#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fine_tune_controlnet_audio 微调测试脚本：生成完整音频并保存。

与 ``fine_tune/test.py`` 结构一致，但用冻结 DiT + ControlNet 分支做采样；每个 item 可选
``control_audio`` 控制条件音频（缺省复用结构音频，与训练默认一致）。控制条件在采样前
``controlnet.prepare`` 注入，采样后 ``clear``。

    阶段一（默认，无 GPU）：文件存在性 + 可解码性 + 歌词解析 + 片段数统计。
    阶段二（--with-model）：加载 VAE + 冻结 DiT + ControlNet 分支，生成完整音频并保存。

用法：

    python test.py --checklist checklist.yaml
    python test.py --checklist checklist.yaml --decode
    python test.py --checklist checklist.yaml --with-model --seed 42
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
from controlnet import AceStepAudioControlNet  # noqa: E402

FRAMES_PER_SEC = 25
AUDIO_FIELDS = ["structure_audio", "timbre_audio", "target_audio"]


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="fine_tune_controlnet_audio 微调测试：生成完整音频")
    p.add_argument("--checklist", required=True, help="检查单 YAML 路径")
    p.add_argument("--decode", action="store_true", help="阶段一额外用 ffmpeg 解码音频验证可解码性")
    p.add_argument("--with-model", action="store_true", help="加载 VAE + 冻结 DiT + ControlNet 生成完整音频")
    p.add_argument("--seed", type=int, default=42, help="采样随机种子（默认 42）")
    p.add_argument("--steps", type=int, default=None, help="采样步数（默认 None=用 shift 的 8 步调度）")
    p.add_argument("--shift", type=float, default=3.0, help="flow-matching 时间表 shift（默认 3.0）")
    p.add_argument("--duration", type=float, default=None, help="生成长度上限（秒，默认=结构音频全长）")
    p.add_argument("--device", default=None, help="设备（默认 cuda:0，无 GPU 时 cpu）")
    p.add_argument("--summary", default=None, help="汇总结果 JSON 路径（默认 checklist 同目录 test_summary.json）")
    return p.parse_args()


# ---------------------------------------------------------------------------
# 阶段一：数据管线检查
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

    fields = list(AUDIO_FIELDS)
    if item.get("control_audio"):
        fields.append("control_audio")
    else:
        r["audios"]["control_audio"] = {"path": None, "note": "未指定，复用结构音频"}

    for field in fields:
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
# 阶段二：生成完整音频（冻结 DiT + ControlNet）
# ---------------------------------------------------------------------------


def _full_lyrics_from_ksc(path: Path) -> str:
    text = path.read_text(encoding="utf-8", errors="replace")
    segs = parse_ksc(text)
    lines = [lyric for _, _, lyric in segs if lyric and lyric.strip().upper() != "MM"]
    return "\n".join(lines)


def _align_len(lat: torch.Tensor, T: int) -> torch.Tensor:
    if lat.shape[0] < T:
        return F.pad(lat, (0, 0, 0, T - lat.shape[0]))
    return lat[:T]


def _save_audio(wav: torch.Tensor, out_path: Path, sr: int) -> None:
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
    controlnet_path: Optional[str],
    control_dim: int,
    prompt: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple:
    """加载冻结 DiT + ControlNet 分支（可选加载权重）+ silence_latent + 文本条件。"""
    from acestep.training_v2.model_loader import (
        load_decoder_for_training,
        load_text_encoder,
        load_silence_latent,
    )
    from acestep.training.dataset_builder_modules.preprocess_text import encode_text

    model = load_decoder_for_training(checkpoint, variant, device, precision)
    model.eval()  # 冻结主模型

    decoder = model.decoder
    controlnet = AceStepAudioControlNet(decoder, control_dim=control_dim).to(device=device, dtype=dtype)
    if controlnet_path:
        ckpt = torch.load(str(Path(controlnet_path) / "controlnet.pt"), map_location=device)
        controlnet.load_state_dict(ckpt["state_dict"])
    controlnet.attach(decoder.layers)
    controlnet.eval()
    model.controlnet = controlnet

    silence_latent = load_silence_latent(checkpoint, device, precision, variant=variant)
    silence_latent = silence_latent.to(device=device, dtype=dtype)

    tokenizer, text_encoder = load_text_encoder(checkpoint, device, precision)
    with torch.no_grad():
        text_hs, text_mask = encode_text(text_encoder, tokenizer, prompt, device, dtype)
    text_hs = text_hs.to(device=device, dtype=dtype)
    text_mask = text_mask.to(device=device, dtype=dtype)

    return model, controlnet, silence_latent, tokenizer, text_encoder, text_hs, text_mask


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
    """对单个 item 生成完整音频（ControlNet 控制条件注入）。"""
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics

    model, controlnet, silence_latent, tokenizer, text_encoder, text_hs, text_mask = stack

    src = encode_audio_to_latents(vae, str(_resolve(base, item["structure_audio"])), max_duration, dtype)
    refer = encode_audio_to_latents(vae, str(_resolve(base, item["timbre_audio"])), max_duration, dtype)

    T = src.shape[0]
    if duration:
        T = min(T, int(round(duration * FRAMES_PER_SEC)))
    src = _align_len(src, T)

    # 控制条件：缺省复用结构音频，否则单独编码并对齐到 T
    ctrl = src
    if item.get("control_audio"):
        ctrl = encode_audio_to_latents(vae, str(_resolve(base, item["control_audio"])), max_duration, dtype)
    ctrl = _align_len(ctrl, T)

    lyric_path = _resolve(base, item["lyric"])
    full_lyrics = _full_lyrics_from_ksc(lyric_path)
    lyric_hs, lyric_mask = encode_lyrics(text_encoder, tokenizer, full_lyrics, device, dtype)
    lyric_hs = lyric_hs.to(device=device, dtype=dtype)
    lyric_mask = lyric_mask.to(device=device, dtype=dtype)

    src_b = src.unsqueeze(0).to(device=device, dtype=dtype)               # [1, T, 64]
    ctrl_b = ctrl.unsqueeze(0).to(device=device, dtype=dtype)             # [1, T, 64]
    chunk_masks = torch.ones(1, T, 64, device=device, dtype=dtype)
    attn_mask = torch.ones(1, T, device=device, dtype=dtype)
    refer_b = refer.unsqueeze(0).to(device=device, dtype=dtype)           # [1, Lr, 64]
    refer_order = torch.zeros(1, device=device, dtype=torch.long)
    is_covers = torch.ones(1, device=device, dtype=torch.long)

    # 注入控制条件，采样全程 hooks 读取；结束后 clear
    controlnet.prepare(ctrl_b)
    try:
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
    finally:
        controlnet.clear()
    target_latents = out["target_latents"]  # [1, T, 64]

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
        "ctrl_reused_struct": item.get("control_audio") is None,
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
    controlnet_path = model_cfg.get("controlnet")
    control_dim = int(cl.get("control", {}).get("control_dim", 64))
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
        print(f"阶段二：生成完整音频（checkpoint={checkpoint}, controlnet={controlnet_path or '随机初始化'}）")
        print("=" * 64)

        from acestep.training_v2.model_loader import load_vae

        print(f"加载 VAE（device={device}）...")
        vae = load_vae(checkpoint, device, precision)
        print("加载冻结 DiT + ControlNet + 文本编码器 + silence_latent ...")
        stack = load_generation_stack(
            checkpoint, variant, precision, controlnet_path, control_dim, prompt, device, dtype
        )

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
