import os
import numpy as np, torch, sys, os
sys.path.insert(0, ".")
from frame_cost import load_aligner, transform_feat
from dataset import NpzReader, build_feature
from fast_soft_dtw import soft_dtw_batched

CACHE = "pitchfix_data/cache"
PPG, VEC = 1280, 256
FEAT = PPG + VEC


def load(sid, route):
    with NpzReader(f"{CACHE}/{route}/{sid}.npz") as z:
        d = z.asdict()
    return build_feature(d, int(d["rvq_codes"].shape[1]))[:, :FEAT]


ids = [i.strip() for i in open("pitchfix_data/ids.txt") if i.strip()]
m = load_aligner(str(Path(os.environ.get("PITCHFIX_ROOT", "/data/code/PythonProjects/pitchfix"))) + "/models/f0_align_e2e/final.pt", 2)


def costs(fot, fts, tau=0.1, band=75):
    x = transform_feat(m, fot, 2)
    y = transform_feat(m, fts, 2)
    C = m.cost(x[None], y[None])[0]
    with torch.enable_grad():
        c = C.detach().requires_grad_(True)
        sd = soft_dtw_batched(c[None], band, tau)
        E = torch.autograd.grad(sd.sum(), c)[0]
    E = E.detach()
    post = ((E * C.detach()).sum(-1) / E.sum(-1).clamp(min=1e-8)).cpu().numpy()
    # 带状 softmin
    T, N = C.shape
    j = torch.arange(N, device=C.device)[None, :]
    i = torch.arange(T, device=C.device)[:, None]
    Cb = C.masked_fill((j - i).abs() > band, 1e6)
    softmin = (-tau * torch.logsumexp(-Cb / tau, dim=-1)).cpu().numpy()
    # 带状矩阵上的完整 soft-DTW（band_rad 设为不限制）
    Cw = C.masked_fill((j - i).abs() > band, 1e4)
    with torch.enable_grad():
        cw = Cw.detach().requires_grad_(True)
        sd2 = soft_dtw_batched(cw[None], T, tau)
        E2 = torch.autograd.grad(sd2.sum(), cw)[0]
    E2 = E2.detach()
    banddtw = ((E2 * Cw.detach()).sum(-1) / E2.sum(-1).clamp(min=1e-8)).cpu().numpy()
    return post, softmin, banddtw


rng = np.random.default_rng(1)
done = 0
tries = 0
while done < 5 and tries < 100:
    tries += 1
    sid = ids[rng.integers(0, len(ids))]
    try:
        fot = load(sid, "outtune")
        fts = load(sid, "timeshift")
    except Exception:
        continue
    T = min(len(fot), len(fts))
    if T < 120:
        continue
    a = int(rng.integers(0, T - 100))
    p, s, b = costs(fot[a:a + 100], fts[a:a + 100])
    print(f"{sid}: post={p.mean():.3f} softmin={s.mean():.3f} banddtw={b.mean():.3f} "
          f"corr(post,softmin)={np.corrcoef(p, s)[0, 1]:.4f} "
          f"corr(post,banddtw)={np.corrcoef(p, b)[0, 1]:.4f}", flush=True)
    done += 1
