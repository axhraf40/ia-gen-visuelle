"""Paramètres des expériences (identiques à la cellule 0.2 du notebook)."""
# 0.2 Paramètres de toutes les expériences (copiés dans configs/config.yaml)
import os, random, time, json, glob, math, zipfile, shutil
import numpy as np
import torch

# Variable d'environnement MODE_RAPIDE=1 pour charger des poids entraînés en mode rapide
MODE_RAPIDE = os.environ.get("MODE_RAPIDE", "0") == "1"
SAUVER_DANS_DRIVE = False    # True = copie results/ et checkpoints/ dans Google Drive

CFG = dict(
    taille_image=128,        # images redimensionnées en 128 x 128
    max_images=1500,         # le sujet conseille 1 000 à 1 500 images
    part_train=0.70, part_val=0.15, part_test=0.15,
    ratios_masque=[0.10, 0.20, 0.40],
    types_masque=["carre", "irregulier", "central"],
    batch=32,
    # GAN
    gan_epoques=60, gan_lr=2e-4, gan_lambda_l1=100.0,
    # VQ-VAE
    vq_epoques=60, vq_lr=1e-3, vq_codes=512, vq_dim=64, vq_beta=0.25,
    # PixelCNN
    pcnn_epoques=60, pcnn_lr=3e-4, pcnn_dim=128, pcnn_couches=12, pcnn_batch=32, temperature=1.0,
    # Évaluation
    n_propositions=4,        # nombre de complétions proposées par image
    n_images_diversite=30,   # images utilisées pour mesurer la diversité
    graine=42,
)
if MODE_RAPIDE:
    CFG.update(max_images=120, gan_epoques=2, vq_epoques=3, pcnn_epoques=2,
               pcnn_couches=4, pcnn_dim=64, n_images_diversite=4)

def fixer_graine(g=CFG["graine"]):
    random.seed(g); np.random.seed(g); torch.manual_seed(g)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(g)

fixer_graine()
DEVICE = torch.device("cuda" if torch.cuda.is_available() else "cpu")
for d in ["data/brut", "results/figures", "results/exemples", "checkpoints", "configs"]:
    os.makedirs(d, exist_ok=True)
