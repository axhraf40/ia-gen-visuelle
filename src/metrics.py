"""Mesures : PSNR, SSIM, LPIPS, L1 dans le trou et diversité."""
import numpy as np
import torch
from .config import DEVICE
from .models import vers_tenseur

from skimage.metrics import peak_signal_noise_ratio, structural_similarity

try:
    import lpips
    _LPIPS = lpips.LPIPS(net="alex", verbose=False).to(DEVICE).eval()
except Exception as e:      # pas d'accès réseau pour les poids AlexNet : LPIPS ignoré
    print("LPIPS indisponible :", e)
    _LPIPS = None

def psnr(a, b):
    return peak_signal_noise_ratio(a, b, data_range=255)

def ssim(a, b):
    return structural_similarity(a, b, channel_axis=2, data_range=255)

@torch.no_grad()
def lpips_lot(a, b, batch=64):
    if _LPIPS is None:
        return np.full(len(a), np.nan)
    out = []
    for i in range(0, len(a), batch):
        out.append(_LPIPS(vers_tenseur(a[i:i + batch]).to(DEVICE), vers_tenseur(b[i:i + batch]).to(DEVICE)).flatten().cpu())
    return torch.cat(out).numpy()

def mesurer(pred, vrai, masques):
    l1 = [np.abs(p.astype(float) - v.astype(float))[m > 0].mean() / 255 for p, v, m in zip(pred, vrai, masques)]
    return dict(PSNR=np.mean([psnr(p, v) for p, v in zip(pred, vrai)]),
                SSIM=np.mean([ssim(p, v) for p, v in zip(pred, vrai)]),
                LPIPS=float(np.nanmean(lpips_lot(pred, vrai))) if _LPIPS else np.nan,
                L1_trou=float(np.mean(l1)))

def diversite(propositions):
    """propositions : (n, N, H, W, 3). LPIPS moyen entre toutes les paires de propositions."""
    n = len(propositions)
    vals = [lpips_lot(propositions[i], propositions[j]).mean() for i in range(n) for j in range(i + 1, n)]
    return float(np.mean(vals)) if vals else np.nan
