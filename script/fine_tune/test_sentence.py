#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""fine_tune 单句生成测试：按歌词时间戳逐句生成音频。

整曲一次采样对长歌会 OOM；这里改为「单句处理」：按 .ksc 时间戳把整曲切成一句一句，
每句用该句对应的结构音频片段当 cover 源、单句歌词当条件，独立跑一次 flow-matching
采样，每句输出一个 wav；可选 ``--stitch`` 按时间戳把各句拼回整曲。

用法：

    python test_sentence.py --checklist checklist.yaml --with-model
    python test_sentence.py --checklist checklist.yaml --with-model --line-limit 3   # 只跑前 3 句
    python test_sentence.py --checklist checklist.yaml --with-model --stitch          # 再拼回整曲

说明：
  - 结构音频全曲只 VAE 编码一次，再按帧索引切片（1 秒 = 25 帧），避免逐句重复编码。
  - 每句时长按时间戳起止换算成 latent 帧数；跳过间奏 [MM] 和过短（< min_seconds）的句子。
  - 输出文件名：``{name}_{idx:04d}_{start:.2f}-{end:.2f}.wav``，并写 ``manifest.json``。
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
import yaml

sys.path.insert(0, str(Path(__file__).resolve().parent))
from train import (  # noqa: E402
    resolve_dtype,
    parse_ksc,
    encode_audio_to_latents,
    _resolve,
    load_config,
    TARGET_SR,
)

FRAMES_PER_SEC = 25
SAMPLES_PER_FRAME = TARGET_SR // FRAMES_PER_SEC  # 1920


def parse_args() -> argparse.Namespace:
    p = argparse.ArgumentParser(description="fine_tune 单句生成测试")
    p.add_argument("--checklist", required=True, help="检查单 YAML 路径")
    p.add_argument("--with-model", action="store_true", help="加载 VAE + DiT（+adapter）逐句生成")
    p.add_argument("--seed", type=int, default=42, help="采样随机种子（默认 42）")
    p.add_argument("--steps", type=int, default=None, help="采样步数（默认 None=用 shift 的 8 步调度）")
    p.add_argument("--shift", type=float, default=3.0, help="flow-matching 时间表 shift（默认 3.0）")
    p.add_argument("--min-seconds", type=float, default=1.0, help="跳过短于此秒数的歌词行")
    p.add_argument("--skip-instrumental", action="store_true", help="跳过间奏 [MM] 行")
    p.add_argument("--line-limit", type=int, default=None, help="只处理前 N 句（快速测试）")
    p.add_argument("--stitch", action="store_true", help="按时间戳把各句拼回整曲")
    p.add_argument("--device", default=None, help="设备（默认 cuda:0）")
    return p.parse_args()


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
    adapter: Optional[str],
    prompt: str,
    device: str,
    dtype: torch.dtype,
) -> Tuple:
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


def run_sentences(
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
    min_seconds: float,
    skip_instrumental: bool,
    line_limit: Optional[int],
    stitch: bool,
    out_dir: Path,
) -> Dict[str, Any]:
    from acestep.training.dataset_builder_modules.preprocess_lyrics import encode_lyrics

    model, silence_latent, tokenizer, text_encoder, text_hs, text_mask = stack

    # 结构音频 / 音色音频各编码一次（结构音频之后按帧索引切片）
    src = encode_audio_to_latents(vae, str(_resolve(base, item["structure_audio"])), max_duration, dtype)  # [Tf, 64]
    refer = encode_audio_to_latents(vae, str(_resolve(base, item["timbre_audio"])), max_duration, dtype)  # [Lr, 64]

    segs = parse_ksc(_resolve(base, item["lyric"]).read_text(encoding="utf-8", errors="replace"))
    valid: List[Tuple[float, float, str]] = []
    for s, e, txt in segs:
        if skip_instrumental and (not txt or txt.strip().upper() == "MM"):
            continue
        if e - s < min_seconds:
            continue
        valid.append((s, e, txt))
    if line_limit:
        valid = valid[:line_limit]

    refer_b = refer.unsqueeze(0).to(device=device, dtype=dtype)
    refer_order = torch.zeros(1, device=device, dtype=torch.long)
    is_covers = torch.ones(1, device=device, dtype=torch.long)

    full_sr_len = src.shape[0] * SAMPLES_PER_FRAME
    stitched = torch.zeros(2, full_sr_len, dtype=torch.float32) if stitch else None

    results: List[Dict[str, Any]] = []
    for idx, (s, e, txt) in enumerate(valid):
        f0 = max(0, int(round(s * FRAMES_PER_SEC)))
        f1 = min(src.shape[0], int(round(e * FRAMES_PER_SEC)))
        if f1 - f0 < max(1, int(min_seconds * FRAMES_PER_SEC)):
            continue
        src_seg = src[f0:f1]  # [T, 64]
        T = src_seg.shape[0]

        lyric_hs, lyric_mask = encode_lyrics(text_encoder, tokenizer, txt, device, dtype)
        lyric_hs = lyric_hs.to(device=device, dtype=dtype)
        lyric_mask = lyric_mask.to(device=device, dtype=dtype)

        src_b = src_seg.unsqueeze(0).to(device=device, dtype=dtype)
        chunk_masks = torch.ones(1, T, 64, device=device, dtype=dtype)
        attn_mask = torch.ones(1, T, device=device, dtype=dtype)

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
        lat = target_latents.transpose(1, 2).contiguous().to(vae.dtype)  # [1, 64, T]
        with torch.inference_mode():
            dec = vae.decode(lat)
            wav = dec.sample  # [1, 2, S]
        wav = wav.float().squeeze(0).cpu()  # [2, S]
        peak = wav.abs().max()
        if peak > 1.0:
            wav = wav / peak

        out_name = f"{item['name']}_{idx:04d}_{s:.2f}-{e:.2f}.wav"
        _save_audio(wav, out_dir / out_name, TARGET_SR)

        if stitched is not None:
            s0 = int(round(s * TARGET_SR))
            s1 = min(s0 + wav.shape[1], full_sr_len)
            if s1 > s0:
                stitched[:, s0:s1] = wav[:, : (s1 - s0)]

        results.append(
            {
                "index": idx,
                "start": round(s, 3),
                "end": round(e, 3),
                "frames": T,
                "audio_duration": round(wav.shape[1] / TARGET_SR, 3),
                "lyric": txt,
                "file": out_name,
            }
        )

    return {"segments": results, "stitched": stitched}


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

    items = cl.get("items", [])
    if not items:
        print("错误：checklist 里没有 items", file=sys.stderr)
        return 1

    device = args.device or ("cuda:0" if torch.cuda.is_available() else "cpu")
    dtype = resolve_dtype(precision)

    if not args.with_model:
        print("单句生成需要 --with-model", file=sys.stderr)
        return 1
    if not checkpoint:
        print("错误：需要 model.checkpoint", file=sys.stderr)
        return 1
    if not prompt:
        print("错误：需要 checklist 里的 prompt", file=sys.stderr)
        return 1

    from acestep.training_v2.model_loader import load_vae

    print(f"加载 VAE（device={device}）...")
    vae = load_vae(checkpoint, device, precision)
    print(f"加载 DiT（adapter={adapter or '无'}）+ 文本编码器 + silence_latent ...")
    stack = load_generation_stack(checkpoint, variant, precision, adapter, prompt, device, dtype)

    for item in items:
        name = item.get("name", "?")
        out_rel = item.get("output")
        if not out_rel:
            print(f"  [{name}] 缺少 output，跳过", file=sys.stderr)
            continue
        out_path = _resolve(base, str(out_rel))
        out_dir = out_path.parent / f"{out_path.stem}_sentences"
        out_dir.mkdir(parents=True, exist_ok=True)

        t0 = time.time()
        print(f"  [{name}] 逐句生成 -> {out_dir}")
        try:
            res = run_sentences(
                item, base, vae, stack, device, dtype, max_duration,
                args.seed, args.steps, args.shift, args.min_seconds,
                args.skip_instrumental, args.line_limit, args.stitch, out_dir,
            )
        except Exception as e:  # noqa: BLE001
            print(f"  [{name}] 生成异常: {e!r}")
            continue

        segs = res["segments"]
        manifest = {
            "item": name,
            "seed": args.seed,
            "shift": args.shift,
            "steps": args.steps,
            "segments": segs,
        }
        (out_dir / "manifest.json").write_text(
            json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8"
        )

        if res["stitched"] is not None:
            stitch_path = out_path.parent / f"{out_path.stem}_stitched.wav"
            _save_audio(res["stitched"], stitch_path, TARGET_SR)
            print(f"  [{name}] 拼回整曲 -> {stitch_path}")

        elapsed = round(time.time() - t0, 1)
        print(f"  [{name}] 完成 {len(segs)} 句，耗时 {elapsed}s")

    return 0


if __name__ == "__main__":
    sys.exit(main())
