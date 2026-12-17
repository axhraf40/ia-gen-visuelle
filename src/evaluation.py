"""Évaluation des trois méthodes (notebooks 02 et 04).

Reprend les cellules 6.1, 6.2 et 6.5 du notebook complet sous forme de fonctions.
"""
import os
import time

import numpy as np
import pandas as pd
import torch
import matplotlib.pyplot as plt

from . import metrics
from .inpaint import inpaint_telea, inpaint_gan, inpaint_vq

TELEA = "Telea (OpenCV)"


def telea_lot(imgs, masques):
    """Telea sur un lot d'images : les pixels du trou sont mis à zéro avant la complétion."""
    return np.stack([inpaint_telea(i * (1 - m[..., None]).astype(np.uint8), m) for i, m in zip(imgs, masques)])


def methodes_inpainting(G=None, vq=None, pcnn=None, device=None, temperature=1.0):
    """Dictionnaire nom -> f(imgs, masques, n) qui renvoie n propositions (n, N, H, W, 3).

    Sans modèles (G, vq, pcnn à None), seule la méthode Telea est fournie.
    """
    methodes = {TELEA: lambda imgs, ms, n: np.stack([telea_lot(imgs, ms)] * n)}
    if G is not None:
        methodes["GAN U-Net"] = lambda imgs, ms, n: inpaint_gan(G, imgs, ms, device, n)
    if vq is not None and pcnn is not None:
        methodes["VQ-VAE + PixelCNN"] = lambda imgs, ms, n: inpaint_vq(vq, pcnn, imgs, ms, device, n, temperature)
    return methodes


def evaluer(methodes, X_test, masques_test, cfg, device):
    """Boucle de la cellule 6.1 : une ligne par configuration de masque et par méthode."""
    lignes = []
    for (t, r), ms in masques_test.items():
        for nom, f in methodes.items():
            if device.type == "cuda":
                torch.cuda.synchronize()
            t0 = time.time()
            pred = f(X_test, ms, 1)[0]
            ms_par_image = 1000 * (time.time() - t0) / len(X_test)
            nd = cfg["n_images_diversite"]
            if nom == TELEA:
                div = 0.0
            elif metrics._LPIPS is None:      # sans LPIPS, la diversité ne peut pas être mesurée
                div = float("nan")
            else:
                div = metrics.diversite(f(X_test[:nd], ms[:nd], cfg["n_propositions"]))
            lignes.append(dict(methode=nom, masque=t, ratio=int(round(r * 100)), **metrics.mesurer(pred, X_test, ms),
                               diversite=div, ms_par_image=ms_par_image))
            print(f"{t:10s} {int(round(r * 100)):2d} %  {nom:18s}  "
                  f"PSNR={lignes[-1]['PSNR']:.2f}  SSIM={lignes[-1]['SSIM']:.3f}")
    return pd.DataFrame(lignes)


def tableaux_synthese(resultats, dossier="results"):
    """Tableaux de la cellule 6.2, écrits en CSV. Renvoie (par_methode, par_ratio, par_type)."""
    colonnes = ["PSNR", "SSIM", "LPIPS", "L1_trou", "diversite", "ms_par_image"]
    par_methode = resultats.groupby("methode")[colonnes].mean().round(3)
    par_ratio = resultats.pivot_table(index="methode", columns="ratio", values=["PSNR", "LPIPS"]).round(3)
    par_type = resultats.pivot_table(index="methode", columns="masque", values="PSNR").round(2)
    par_methode.to_csv(os.path.join(dossier, "tableau_par_methode.csv"))
    par_ratio.to_csv(os.path.join(dossier, "tableau_par_ratio.csv"))
    par_type.to_csv(os.path.join(dossier, "tableau_par_type_masque.csv"))
    return par_methode, par_ratio, par_type


def tableau_couts(methodes, G, vq, pcnn, durees, dossier="results"):
    """Paramètres et durée d'entraînement de chaque méthode (durées en secondes, écrites par le notebook 03)."""
    n_params = lambda *ms: sum(p.numel() for m in ms for p in m.parameters()) / 1e6
    couts = pd.DataFrame({"methode": list(methodes),
                          "parametres_M": [0, n_params(G), n_params(vq, pcnn)],
                          "entrainement_min": [0, durees["duree_gan"] / 60,
                                               (durees["duree_vq"] + durees["duree_pcnn"]) / 60]}).round(2)
    couts.to_csv(os.path.join(dossier, "tableau_couts.csv"), index=False)
    return couts


def figure_exemples(methodes, X_test, masques_test, type_masque, ratio, indices=(0, 1, 2, 3), nom_fichier=None):
    """Cellule 6.5 : une ligne par image, une colonne par méthode, plus l'entrée et l'original."""
    ms = masques_test[(type_masque, ratio)][list(indices)]
    imgs = X_test[list(indices)]
    colonnes = [("Entrée abîmée", np.where(ms[..., None] > 0, 255, imgs).astype(np.uint8))]
    for nom, f in methodes.items():
        colonnes.append((nom, f(imgs, ms, 1)[0]))
    colonnes.append(("Original", imgs))
    fig, ax = plt.subplots(len(indices), len(colonnes), figsize=(2.3 * len(colonnes), 2.3 * len(indices)),
                           squeeze=False)
    for j, (titre, ims) in enumerate(colonnes):
        for i in range(len(indices)):
            ax[i, j].imshow(ims[i]); ax[i, j].axis("off")
        ax[0, j].set_title(titre, fontsize=9)
    plt.suptitle(f"Masque {type_masque}, {int(round(ratio * 100))} % de l'image")
    plt.tight_layout()
    if nom_fichier:
        os.makedirs(os.path.dirname(nom_fichier) or ".", exist_ok=True)
        plt.savefig(nom_fichier, dpi=130)
    plt.show()
