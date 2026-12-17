"""Complétion d'images avec les trois méthodes."""
import numpy as np
import cv2
import torch
import torch.nn.functional as F
from .models import vers_tenseur, vers_uint8

def inpaint_telea(img_uint8, masque, rayon=5):
    return cv2.inpaint(img_uint8, (masque > 0).astype(np.uint8), rayon, cv2.INPAINT_TELEA)

@torch.no_grad()
def inpaint_gan(G, imgs_uint8, masques, device, n=1, batch=64):
    """Renvoie (n, N, H, W, 3) : n propositions par image grâce au dropout actif."""
    G.eval()
    res = []
    for k in range(n):
        sorties = []
        for i in range(0, len(imgs_uint8), batch):
            x = vers_tenseur(imgs_uint8[i:i + batch]).to(device)
            m = torch.from_numpy(masques[i:i + batch])[:, None].float().to(device)
            y = G(x * (1 - m), m, garder_dropout=(n > 1))
            sorties.append(vers_uint8(y * m + x * (1 - m)))
        res.append(np.concatenate(sorties))
    return np.stack(res)

@torch.no_grad()
def inpaint_vq(vq, pcnn, imgs_uint8, masques, device, n=1, temperature=1.0, batch=64):
    """Complète les codes inconnus un par un (ordre de lecture). Renvoie (n, N, H, W, 3)."""
    vq.eval(); pcnn.eval()
    k = pcnn.k
    res = []
    for _ in range(n):
        sorties = []
        for i in range(0, len(imgs_uint8), batch):
            x = vers_tenseur(imgs_uint8[i:i + batch]).to(device)
            mp = torch.from_numpy(masques[i:i + batch])[:, None].float().to(device)
            codes = vq.encoder_indices(x * (1 - mp))
            ml = F.max_pool2d(mp, 4)[:, 0] > 0
            visibles = codes.masked_fill(ml, k)
            h = pcnn.conditionnement(visibles)
            codes = visibles.clone()
            codes[ml] = 0
            positions = ml.any(0).nonzero().tolist()     # cases inconnues dans au moins une image
            for (r, c) in positions:                     # nonzero() renvoie l'ordre de lecture
                # Trois économies : seules les images où (r, c) est inconnue, seules les lignes 0..r
                # (le réseau est causal) et seule la sortie de la case (r, c).
                qui = ml[:, r, c].nonzero()[:, 0]
                with torch.autocast("cuda", enabled=(device.type == "cuda")):
                    logits = pcnn(codes[qui, :r + 1], h[qui, :, :r + 1], (r, c))[:, :, 0, 0]
                proba = F.softmax(logits.float() / temperature, -1)
                codes[qui, r, c] = torch.multinomial(proba, 1)[:, 0]
            y = vq.decoder_indices(codes)
            sorties.append(vers_uint8(y * mp + x * (1 - mp)))
        res.append(np.concatenate(sorties))
    return np.stack(res)
