"""Sauvegarde de la configuration d'entraînement et chargement des poids (notebooks 03, 04 et 05)."""
import json
import os

import torch

from .config import CFG
from .models import GenerateurUNet, VQVAE, PixelCNNConditionnel

FICHIER_CONFIG_ENTRAINEMENT = "checkpoints/config_entrainement.json"
FICHIER_DUREES = "results/durees_entrainement.json"


def sauver_config_entrainement(cfg, chemin=FICHIER_CONFIG_ENTRAINEMENT):
    """Garde la configuration utilisée pour l'entraînement (les tailles du PixelCNN en dépendent)."""
    os.makedirs(os.path.dirname(chemin), exist_ok=True)
    with open(chemin, "w", encoding="utf-8") as f:
        json.dump(cfg, f, indent=1)


def lire_config_entrainement(chemin=FICHIER_CONFIG_ENTRAINEMENT):
    """Configuration écrite par le notebook 03, ou CFG courant si le fichier n'existe pas."""
    if os.path.exists(chemin):
        with open(chemin, encoding="utf-8") as f:
            return json.load(f)
    return dict(CFG)


def charger_modeles(cfg, device, dossier="checkpoints"):
    """Recrée le GAN, le VQ-VAE et le PixelCNN et charge leurs poids. Renvoie (G, vq, pcnn)."""
    def charger(modele, fichier):
        chemin = os.path.join(dossier, fichier)
        if not os.path.exists(chemin):
            raise FileNotFoundError(f"{chemin} introuvable : exécuter d'abord notebooks/03_modeles.ipynb.")
        modele.load_state_dict(torch.load(chemin, map_location=device))
        return modele.to(device).eval()

    G = charger(GenerateurUNet(), "gan_generateur.pt")
    vq = charger(VQVAE(cfg["vq_codes"], cfg["vq_dim"]), "vqvae.pt")
    pcnn = charger(PixelCNNConditionnel(cfg["vq_codes"], cfg["pcnn_dim"], cfg["pcnn_couches"]), "pixelcnn.pt")
    return G, vq, pcnn
