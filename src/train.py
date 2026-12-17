"""Boucles d'entraînement du GAN, du VQ-VAE et du PixelCNN."""
import math
import time
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from .models import *  # noqa: F401,F403
from .models import vers_tenseur, augmenter, GenerateurUNet, DiscriminateurPatch, VQVAE, PixelCNNConditionnel
from .masks import masque_aleatoire

def lots_masques(n, T, rng):
    return torch.from_numpy(np.stack([masque_aleatoire(T, rng) for _ in range(n)])[:, None])

def entrainer_gan(X_train, X_val, cfg, device):
    G, D = GenerateurUNet().to(device), DiscriminateurPatch().to(device)
    opt_g = torch.optim.Adam(G.parameters(), cfg["gan_lr"], betas=(0.5, 0.999))
    opt_d = torch.optim.Adam(D.parameters(), cfg["gan_lr"], betas=(0.5, 0.999))
    xt = vers_tenseur(X_train)
    rng = np.random.default_rng(0)
    historique = []
    for ep in range(cfg["gan_epoques"]):
        G.train(); D.train()
        perm = torch.randperm(len(xt))
        t0, sg, sd, nb = time.time(), 0.0, 0.0, 0
        for i in range(0, len(xt), cfg["batch"]):
            x = augmenter(xt[perm[i:i + cfg["batch"]]]).to(device)
            m = lots_masques(len(x), x.shape[-1], rng).to(device)
            x_abime = x * (1 - m)
            sortie = G(x_abime, m)
            compo = sortie * m + x * (1 - m)
            # Discriminateur (LSGAN) : réel -> 1, généré -> 0
            d_reel, d_faux = D(x, m), D(compo.detach(), m)
            perte_d = 0.5 * (F.mse_loss(d_reel, torch.ones_like(d_reel))
                             + F.mse_loss(d_faux, torch.zeros_like(d_faux)))
            opt_d.zero_grad(); perte_d.backward(); opt_d.step()
            # Générateur : tromper D + rester proche de l'original (L1 pondérée sur le trou)
            pred = D(compo, m)
            perte_l1 = ((sortie - x).abs() * (1 + 5 * m)).mean()
            perte_g = F.mse_loss(pred, torch.ones_like(pred)) + cfg["gan_lambda_l1"] * perte_l1
            opt_g.zero_grad(); perte_g.backward(); opt_g.step()
            sg += perte_g.item(); sd += perte_d.item(); nb += 1
        historique.append(dict(epoque=ep + 1, perte_G=sg / nb, perte_D=sd / nb))
        print(f"GAN époque {ep + 1}/{cfg['gan_epoques']}  G={sg / nb:.3f}  D={sd / nb:.3f}  ({time.time() - t0:.0f} s)")
    return G, pd.DataFrame(historique)

def entrainer_vqvae(X_train, X_val, cfg, device):
    vq = VQVAE(cfg["vq_codes"], cfg["vq_dim"]).to(device)
    opt = torch.optim.Adam(vq.parameters(), cfg["vq_lr"])
    xt, xv = vers_tenseur(X_train), vers_tenseur(X_val)
    historique = []
    for ep in range(cfg["vq_epoques"]):
        vq.train()
        perm = torch.randperm(len(xt))
        s, sp, nb = 0.0, 0.0, 0
        for i in range(0, len(xt), cfg["batch"]):
            x = augmenter(xt[perm[i:i + cfg["batch"]]]).to(device)
            recon, eng, _, perp = vq(x)
            perte = F.mse_loss(recon, x) + cfg["vq_beta"] * eng
            opt.zero_grad(); perte.backward(); opt.step()
            s += perte.item(); sp += perp.item(); nb += 1
        vq.eval()
        with torch.no_grad():
            recon = vq(xv[:256].to(device))[0]
            mse_val = F.mse_loss(recon, xv[:256].to(device)).item()
        psnr_val = 10 * math.log10(4 / mse_val)       # images dans [-1, 1] : écart max = 2
        historique.append(dict(epoque=ep + 1, perte=s / nb, perplexite=sp / nb, psnr_recon_val=psnr_val))
        print(f"VQ-VAE époque {ep + 1}/{cfg['vq_epoques']}  perte={s / nb:.4f}  "
              f"perplexité={sp / nb:.0f}  PSNR recon. val={psnr_val:.2f} dB")
    return vq, pd.DataFrame(historique)

def masque_latent(masques_pixels, facteur=4):
    """Une case latente est inconnue si au moins un de ses 4 x 4 pixels est manquant."""
    return F.max_pool2d(masques_pixels, facteur) > 0

@torch.no_grad()
def codes_entree(vq, x, mp, k):
    """Codes de l'image entière (cible) et codes vus par le modèle quand le trou est présent."""
    vrais = vq.encoder_indices(x)
    abimes = vq.encoder_indices(x * (1 - mp))
    ml = masque_latent(mp)[:, 0]
    visibles = abimes.masked_fill(ml, k)                 # code k = « inconnu »
    entree = torch.where(ml, vrais, abimes)              # ce que voit la partie autorégressive
    return vrais, visibles, entree, ml

def entrainer_pixelcnn(vq, X_train, X_val, cfg, device):
    k = cfg["vq_codes"]
    vq.eval()
    xt, xv = vers_tenseur(X_train), vers_tenseur(X_val)
    pcnn = PixelCNNConditionnel(k, cfg["pcnn_dim"], cfg["pcnn_couches"]).to(device)
    opt = torch.optim.Adam(pcnn.parameters(), cfg["pcnn_lr"])
    rng = np.random.default_rng(1)
    T = cfg["taille_image"]
    historique = []

    def perte_lot(x):
        x = x.to(device)
        mp = lots_masques(len(x), T, rng).to(device)
        vrais, visibles, entree, ml = codes_entree(vq, x, mp, k)
        logits = pcnn(entree, pcnn.conditionnement(visibles))
        ce = F.cross_entropy(logits, vrais, reduction="none")
        return (ce * ml).sum() / ml.sum().clamp(min=1)    # on ne note que les codes manquants

    for ep in range(cfg["pcnn_epoques"]):
        pcnn.train()
        perm = torch.randperm(len(xt))
        s, nb = 0.0, 0
        for i in range(0, len(xt), cfg["pcnn_batch"]):
            perte = perte_lot(augmenter(xt[perm[i:i + cfg["pcnn_batch"]]]))
            opt.zero_grad(); perte.backward(); opt.step()
            s += perte.item(); nb += 1
        pcnn.eval()
        with torch.no_grad():
            pv = np.mean([perte_lot(xv[i:i + cfg["pcnn_batch"]]).item() for i in range(0, len(xv), cfg["pcnn_batch"])])
        historique.append(dict(epoque=ep + 1, nll_train=s / nb, nll_val=pv))
        print(f"PixelCNN époque {ep + 1}/{cfg['pcnn_epoques']}  NLL train={s / nb:.3f}  val={pv:.3f}")
    return pcnn, pd.DataFrame(historique)
