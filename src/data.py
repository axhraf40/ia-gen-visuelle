"""Chargement, nettoyage et génération de secours des images."""
import os
import hashlib
import numpy as np
from PIL import Image

# 1.2 Fonctions de chargement des images
import hashlib
from PIL import Image

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")

def lister_images(dossier):
    fichiers = []
    for racine, _, noms in os.walk(dossier):
        fichiers += [os.path.join(racine, n) for n in noms if n.lower().endswith(EXTENSIONS)]
    return sorted(fichiers)

def charger_carre(chemin, taille):
    """Ouvre une image, la recadre au centre en carré et la redimensionne."""
    img = Image.open(chemin).convert("RGB")
    w, h = img.size
    c = min(w, h)
    img = img.crop(((w - c) // 2, (h - c) // 2, (w - c) // 2 + c, (h - c) // 2 + c))
    return np.asarray(img.resize((taille, taille), Image.BICUBIC), dtype=np.uint8)

def motif_synthetique(taille, rng):
    """Motif géométrique à symétrie d'ordre 8 inspiré des zelliges (secours sans données)."""
    yy, xx = np.mgrid[0:taille, 0:taille] / taille
    periode = rng.choice([2, 3, 4])
    u = (xx * periode) % 1 - 0.5
    v = (yy * periode) % 1 - 0.5
    r = np.sqrt(u ** 2 + v ** 2)
    th = np.arctan2(v, u)
    k = rng.choice([6, 8, 12])
    etoile = r < (0.25 + 0.12 * np.cos(k * th + rng.uniform(0, np.pi)))
    anneau = np.abs(r - rng.uniform(0.30, 0.42)) < 0.03
    losange = (np.abs(u) + np.abs(v)) < rng.uniform(0.15, 0.3)
    palette = np.array([[16, 70, 140], [240, 236, 220], [20, 110, 70], [190, 120, 40], [30, 30, 30],
                        [170, 40, 40]], dtype=np.uint8)
    couleurs = palette[rng.choice(len(palette), 4, replace=False)]
    img = np.empty((taille, taille, 3), dtype=np.uint8)
    img[:] = couleurs[0]
    img[etoile] = couleurs[1]
    img[losange] = couleurs[2]
    img[anneau] = couleurs[3]
    bruit = rng.normal(0, 6, img.shape)
    return np.clip(img + bruit, 0, 255).astype(np.uint8)

def construire_jeu(fichiers, taille, max_images, graine=42):
    images, sources, vus = [], [], set()
    for f in fichiers:
        try:
            im = charger_carre(f, taille)
        except Exception as e:
            print("Ignorée :", f, e)
            continue
        h = hashlib.md5(im[::4, ::4].tobytes()).hexdigest()
        if h in vus:
            continue
        vus.add(h)
        images.append(im)
        sources.append(f)
    rng = np.random.default_rng(graine)
    idx = rng.permutation(len(images))[:max_images]
    return np.stack([images[i] for i in idx]), [sources[i] for i in idx]
