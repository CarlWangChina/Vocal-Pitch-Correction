#!/usr/bin/env python3
# -*- coding: utf-8 -*-
"""GAN 冒烟测试: 小模型 + latent 判别器前向/反向, 验证 D/G 两步训练逻辑。"""
import os
import torch

from model import FsqAlignConfig, FsqAlignModel, LatentDiscriminator
from train import code_loss, lsgan_d_loss, lsgan_g_loss, feature_matching_loss

torch.manual_seed(0)
dev = "cuda:0"

cfg = FsqAlignConfig(
    d_model=128, n_head=4, n_enc_layers=1, n_dec_layers=1, d_ff=256,
    ppg_dim=1280, vec_dim=256, latent_dim=64, fsq_levels=17,
    fsq_scale_path=str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/audio_align_ace/fsq_scale.npy",
)

model = FsqAlignModel(cfg).to(dev)
disc = LatentDiscriminator(latent_dim=64).to(dev)

opt = torch.optim.AdamW(model.parameters(), lr=1e-4)
opt_d = torch.optim.AdamW(disc.parameters(), lr=1e-4, betas=(0.5, 0.9))

B, T, D = 2, 64, 64
feat_ts = torch.randn(B, T, cfg.feat_dim, device=dev)
feat_ot = torch.randn(B, T, cfg.feat_dim, device=dev)
fsq_codes = torch.randint(0, 17, (B, T, D), device=dev)
mask = torch.zeros(B, T, dtype=torch.bool, device=dev)
mask[:, -8:] = True  # 部分填充

fsq_logits = model(feat_ts, feat_ot, fsq_codes, enc_padding_mask=mask, dec_padding_mask=mask)
print("logits", tuple(fsq_logits.shape))

ce = code_loss(fsq_logits, fsq_codes, mask)

# 验证 STE: 前向值 = 硬量化, 梯度可回传
real = model.dequantize(fsq_codes)
fake = model.dequantize_ste(fsq_logits)
hard_ref = model.dequantize(fsq_logits.argmax(-1))
assert torch.allclose(fake.detach(), hard_ref, atol=1e-6), "STE 前向值应等于硬量化"
assert fake.requires_grad, "STE 假样本应可导"
print("STE 前向=硬量化 OK, fake requires_grad OK, 值范围 [%.2f, %.2f]" % (fake.min(), fake.max()))

pad = mask.unsqueeze(-1)
fake = torch.where(pad, real, fake)
real_in = real.permute(0, 2, 1)
fake_in = fake.permute(0, 2, 1)

# D step
real_out, real_feats = disc(real_in)
fake_out_d, _ = disc(fake_in.detach())
d_loss = lsgan_d_loss(real_out, fake_out_d)
opt_d.zero_grad()
d_loss.backward()
torch.nn.utils.clip_grad_norm_(disc.parameters(), 1.0)
opt_d.step()
print("D step OK  d_loss=%.4f  out_shape=%s" % (d_loss.item(), tuple(real_out.shape)))

# G step
fake_out, fake_feats = disc(fake_in)
adv = lsgan_g_loss(fake_out)
fm = feature_matching_loss(real_feats, fake_feats)
loss = ce + 1.0 * adv + 2.0 * fm
opt.zero_grad()
loss.backward()
torch.nn.utils.clip_grad_norm_(model.parameters(), 1.0)
opt.step()
print("G step OK  ce=%.4f adv=%.4f fm=%.4f total=%.4f" % (ce.item(), adv.item(), fm.item(), loss.item()))

g = model.fsq_heads[0].weight.grad
print("fsq_heads[0].weight.grad %s absmean=%.3e" % (tuple(g.shape), g.abs().mean().item()))
print("判别器参数量 %.2fM" % (sum(p.numel() for p in disc.parameters()) / 1e6))
print("ALL OK")
