#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""p40 部署自检: 路径改写 + import 链 + 模型加载 + 单窗推理。

在 p40 上跑(diffpitcher env):
    cd /data/nfs/xiaoyu/audio_edit && python p40_selfcheck.py
"""
from __future__ import annotations

import os
import sys
from pathlib import Path

ROOT = Path("/data/nfs/xiaoyu/audio_edit")
os.environ.setdefault("PYTORCH_CUDA_ALLOC_CONF", "expandable_segments:True")

fails = []


def ck(name, ok, detail=""):
    print(f"[{'OK ' if ok else 'FAIL'}] {name} {detail}")
    if not ok:
        fails.append(name)
    return ok


print("=" * 74)
print("p40 部署自检")
print("=" * 74)

# 1. 环境
import torch  # noqa: E402
ck("torch", True, f"{torch.__version__} cuda={torch.version.cuda} avail={torch.cuda.is_available()}")
if torch.cuda.is_available():
    p = torch.cuda.get_device_properties(0)
    print(f"         GPU0: {p.name} {p.total_memory/2**30:.1f}G cc={p.major}.{p.minor}")

# 2. 目录/权重
need = {
    "rvq_codebook.npy": ROOT / "audio_align_ace_rvq/rvq_codebook.npy",
    "ckpt latest.pt": ROOT / "models/audio_align_ace_rvq/latest.pt",
    "ACE VAE": ROOT / "models/ace-step/vae",
    "whisper large-v2": ROOT / "samoye/whisper_pretrain/large-v2.pt",
    "hubert": ROOT / "samoye/hubert_pretrain/hubert-soft-0d54a1f4.pt",
    "vits": ROOT / "samoye/vits_pretrain/sovits_spk_1700h_0020.pt",
    "crepe": ROOT / "samoye/crepe/assets/full.pth",
}
for k, p in need.items():
    ck(k, p.exists(), f"{p}" if p.exists() else f"缺失 {p}")

# 3. 绝对路径改写检查(源码里写死 /home/w-4090 的地方必须能被 ROOT 覆盖)
print("\n--- 源码硬编码路径扫描 ---")
for f in list((ROOT / "audio_align_ace_rvq").glob("*.py")) + list((ROOT / "audio_align_ace").glob("*.py")):
    txt = f.read_text(encoding="utf-8", errors="ignore")
    hits = [ln.strip() for ln in txt.splitlines()
            if "/home/w-4090" in ln and not ln.strip().startswith("#")]
    if hits:
        print(f"  {f.name}: {len(hits)} 处")
        for h in hits[:3]:
            print(f"     {h[:110]}")

# 4. import 链(复刻 pipeline_align_svc 的 sys.path 顺序)
print("\n--- import 链 ---")
RVQ = ROOT / "audio_align_ace_rvq"
ACE = ROOT / "audio_align_ace"
PRE = ROOT / "script" / "data_preprocess"
for p in (RVQ, ACE, PRE):
    sys.path.insert(0, str(p))
try:
    import test_align_common as common
    common.add_paths()
    sys.path.insert(0, str(RVQ))
    import model as _md
    import dataset as _ds
    from model import RvqAlignConfig, RvqAlignModel
    from dataset import build_feature
    from samoye_feats import SamoyeExtractor
    import audio_convert as ac
    ck("import chain", "ace_rvq" in _md.__file__, f"model={_md.__file__}")
    ck("import chain", "ace_rvq" in _ds.__file__, f"dataset={_ds.__file__}")
except Exception as e:  # noqa: BLE001
    ck("import chain", False, repr(e))
    raise SystemExit(1)

# 5. 加载对齐模型
print("\n--- 加载对齐模型 ---")
ckpt = ROOT / "models/audio_align_ace_rvq/latest.pt"
ckpt_obj = torch.load(ckpt, map_location="cpu", weights_only=False)
mc = ckpt_obj["config"]["model"]
cfg = RvqAlignConfig(
    d_model=mc["d_model"], n_head=mc["n_head"], n_enc_layers=mc["n_enc_layers"],
    n_dec_layers=mc["n_dec_layers"], d_ff=mc["d_ff"], dropout=mc["dropout"],
    ppg_dim=mc["ppg_dim"], vec_dim=mc["vec_dim"], mel_dim=mc["mel_dim"],
    latent_dim=mc["latent_dim"], num_quantizers=mc["num_quantizers"],
    codebook_size=mc["codebook_size"], f0_bins=mc["f0_bins"],
    rope_base=mc["rope_base"], max_seq_len=mc["max_seq_len"],
    rvq_codebook_path=str(ROOT / "audio_align_ace_rvq/rvq_codebook.npy"),
)
dev = "cuda:0"
net = RvqAlignModel(cfg).to(dev).eval()
net.load_state_dict(ckpt_obj["model"])
ck("load align model", True, f"step={ckpt_obj.get('step')} params={sum(p.numel() for p in net.parameters())/1e6:.0f}M")

# 6. 假数据跑一次 generate(证明 kernel 在 sm_60 上能跑, 不必等特征)
print("\n--- 假数据 generate(750 帧) ---")
T = 750
try:
    torch.manual_seed(0)
    ft = torch.randn(1, T, 1638, device=dev)
    fo = torch.randn(1, T, 1638, device=dev)
    ct = torch.randint(0, 1024, (1, T, 16), device=dev)
    co = torch.randint(0, 1024, (1, T, 16), device=dev)
    with torch.no_grad():
        codes, f0b, lat = net.generate(ft, fo, ct, co, readout="proj")
    ck("generate(fp32)", True, f"codes={tuple(codes.shape)} f0={tuple(f0b.shape)} lat={tuple(lat.shape)} "
                              f"vram={torch.cuda.max_memory_allocated()/2**30:.1f}G")
except Exception as e:  # noqa: BLE001
    ck("generate(fp32)", False, repr(e)[:300])

# 7. 半精度可用性(P40 无 bf16)
print("\n--- 精度支持 ---")
try:
    x = torch.randn(64, 64, device=dev, dtype=torch.bfloat16)
    (x @ x).sum().item()
    ck("bfloat16", True, "可用")
except Exception as e:  # noqa: BLE001
    ck("bfloat16", False, f"不可用: {repr(e)[:90]} (P40 预期, 用 fp32/fp16)")
try:
    x = torch.randn(64, 64, device=dev, dtype=torch.float16)
    (x @ x).sum().item()
    ck("float16", True, "可用")
except Exception as e:  # noqa: BLE001
    ck("float16", False, repr(e)[:90])

print("\n" + "=" * 74)
print(f"结果: {'全部通过' if not fails else '失败项: ' + ', '.join(fails)}")
print("=" * 74)
sys.exit(0 if not fails else 1)
