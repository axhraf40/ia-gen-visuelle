"""Démo Gradio : restauration de zelliges par inpainting.

Lancement local (depuis la racine du dépôt) :
    pip install -r requirements.txt
    python demo/app.py

Les poids doivent se trouver dans checkpoints/ (gan_generateur.pt, vqvae.pt, pixelcnn.pt),
produits par le notebook. Sur Hugging Face Spaces, ce fichier sert de point d'entrée.
"""
import os
import sys

RACINE = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, RACINE)
os.chdir(RACINE)

import numpy as np
import torch
import gradio as gr
from PIL import Image
import cv2

from src.config import CFG, DEVICE
from src.models import GenerateurUNet, VQVAE, PixelCNNConditionnel
from src.inpaint import inpaint_telea, inpaint_gan, inpaint_vq

T = CFG["taille_image"]

def charger(modele, fichier):
    modele.load_state_dict(torch.load(os.path.join("checkpoints", fichier), map_location=DEVICE))
    return modele.to(DEVICE).eval()

G = charger(GenerateurUNet(), "gan_generateur.pt")
vq = charger(VQVAE(CFG["vq_codes"], CFG["vq_dim"]), "vqvae.pt")
pcnn = charger(PixelCNNConditionnel(CFG["vq_codes"], CFG["pcnn_dim"], CFG["pcnn_couches"]), "pixelcnn.pt")

import glob

import gradio as gr

def extraire_masque(editeur, T):
    """Le masque = pixels peints sur le calque (canal alpha > 0) ou différents du fond."""
    fond = editeur["background"]
    masque = np.zeros(fond.shape[:2], np.float32)
    for calque in editeur.get("layers") or []:
        if calque is not None and calque.ndim == 3 and calque.shape[2] == 4:
            masque = np.maximum(masque, (calque[..., 3] > 0).astype(np.float32))
    if masque.sum() == 0 and editeur.get("composite") is not None:
        diff = np.abs(editeur["composite"][..., :3].astype(int) - fond[..., :3].astype(int)).sum(-1)
        masque = (diff > 30).astype(np.float32)
    return cv2.resize(masque, (T, T), interpolation=cv2.INTER_NEAREST)

def restaurer(editeur, methode):
    if editeur is None or editeur.get("background") is None:
        raise gr.Error("Chargez d'abord une image.")
    fond = editeur["background"][..., :3].astype(np.uint8)
    img = np.asarray(Image.fromarray(fond).resize((T, T), Image.BICUBIC))
    m = extraire_masque(editeur, T)
    if m.sum() == 0:
        raise gr.Error("Peignez la zone à restaurer avec le pinceau.")
    n = CFG["n_propositions"]
    if methode == "VQ-VAE + PixelCNN":
        props = inpaint_vq(vq, pcnn, img[None], m[None], DEVICE, n, CFG["temperature"])[:, 0]
    elif methode == "GAN U-Net":
        props = inpaint_gan(G, img[None], m[None], DEVICE, n)[:, 0]
    else:
        props = [inpaint_telea((img * (1 - m[..., None])).astype(np.uint8), m)]
    abime = np.where(m[..., None] > 0, 255, img).astype(np.uint8)
    agrandir = lambda a: np.asarray(Image.fromarray(a).resize((256, 256), Image.NEAREST))
    return agrandir(abime), [(agrandir(p), f"Proposition {i + 1}") for i, p in enumerate(props)]

with gr.Blocks(title="Restauration de zelliges") as demo:
    gr.Markdown("## Restauration de zelliges par inpainting\nChargez une image, peignez la zone abîmée, "
                "puis cliquez sur **Restaurer**. Les propositions sont des reconstructions plausibles, pas l'original.")
    with gr.Row():
        editeur = gr.ImageEditor(type="numpy", label="Image et zone à restaurer",
                                 brush=gr.Brush(colors=["#ff00ff"], default_size=16), height=420)
        with gr.Column():
            methode = gr.Radio(["VQ-VAE + PixelCNN", "GAN U-Net", "Telea (OpenCV)"],
                               value="VQ-VAE + PixelCNN", label="Méthode")
            bouton = gr.Button("Restaurer", variant="primary")
            vue_masque = gr.Image(label="Entrée vue par le modèle (128 × 128)")
    galerie = gr.Gallery(label="Propositions", columns=4, height=300)
    bouton.click(restaurer, [editeur, methode], [vue_masque, galerie])
    if "X_test" in globals():   # dans le notebook : 3 images de test servent d'exemples
        os.makedirs("results/exemples", exist_ok=True)
        for i in range(3):
            Image.fromarray(X_test[i]).resize((256, 256), Image.BICUBIC).save(f"results/exemples/demo_{i}.png")
    exemples = [[p] for p in sorted(glob.glob("results/exemples/demo_*.png"))]
    if exemples:
        gr.Examples(exemples, [editeur])


if __name__ == "__main__":
    demo.launch()
