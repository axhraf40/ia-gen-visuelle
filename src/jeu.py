"""Préparation, sauvegarde et chargement du jeu de données partagé par les notebooks 01 à 05.

Le notebook 01 construit le jeu (images 128 x 128, découpage 70/15/15, masques de test fixes)
et l'écrit dans data/jeu_128.npz. Les notebooks suivants le relisent avec charger_jeu().
"""
import os
import sys
import zipfile

import numpy as np
import pandas as pd

from .data import lister_images, construire_jeu, motif_synthetique
from .masks import GENERATEURS

KAGGLE_DATASET = "anassiguedmi/moroccan-zellige"
URL_KAGGLE = "https://www.kaggle.com/datasets/anassiguedmi/moroccan-zellige"
LICENCE_KAGGLE = "ODbL (Open Database License)"
FICHIER_JEU = "data/jeu_128.npz"
GRAINE_MASQUES_TEST = 1234


def telecharger_kaggle(dataset=KAGGLE_DATASET):
    """Télécharge le jeu avec kagglehub et renvoie le dossier local des images.

    Dans Colab, KAGGLE_USERNAME et KAGGLE_KEY sont lus dans l'onglet Secrets s'ils y sont définis.
    """
    if "google.colab" in sys.modules:
        from google.colab import userdata
        for cle in ["KAGGLE_USERNAME", "KAGGLE_KEY"]:
            try:
                os.environ[cle] = userdata.get(cle)
            except Exception:
                pass
    import kagglehub
    return kagglehub.dataset_download(dataset)


def obtenir_images(source, cfg, dataset=KAGGLE_DATASET, chemin_zip="zelliges.zip",
                   dossier="data/brut"):
    """Renvoie (X, sources) : images uint8 (N, T, T, 3) mélangées, et l'origine de chaque image.

    source : "kaggle", "zip", "drive" ou "dossier" (dossier d'images), ou "synthetique".
    """
    T = cfg["taille_image"]
    if source == "synthetique":
        rng = np.random.default_rng(cfg["graine"])
        X = np.stack([motif_synthetique(T, rng) for _ in range(cfg["max_images"])])
        return X, [f"synthetique_{i:04d}" for i in range(len(X))]
    if source == "kaggle":
        dossier = telecharger_kaggle(dataset)
    elif source == "zip":
        with zipfile.ZipFile(chemin_zip) as z:
            z.extractall("data/brut")
        dossier = "data/brut"
    elif source == "drive":
        from google.colab import drive
        drive.mount("/content/drive")
    elif source != "dossier":
        raise ValueError(f"Source inconnue : {source}")
    fichiers = lister_images(dossier)
    print(len(fichiers), "fichiers image trouvés dans", dossier)
    return construire_jeu(fichiers, T, cfg["max_images"], cfg["graine"])


def decouper(X, cfg):
    """Découpage 70/15/15 dans l'ordre (les images sont déjà mélangées par construire_jeu)."""
    n = len(X)
    n_train = int(cfg["part_train"] * n)
    n_val = int(cfg["part_val"] * n)
    return X[:n_train], X[n_train:n_train + n_val], X[n_train + n_val:]


def fiche_sources(sources, n_train, n_val, n_test, source, dataset=KAGGLE_DATASET):
    """Tableau d'une ligne par image : fichier, découpage, source, auteur, URL, licence."""
    if source == "kaggle":
        origine = f"kaggle:{dataset}"
        auteur = f"{dataset.split('/')[0]} (Kaggle)"
        url = f"https://www.kaggle.com/datasets/{dataset}"
        licence = LICENCE_KAGGLE if dataset == KAGGLE_DATASET else "à compléter"
    elif source == "synthetique":
        origine, auteur, url, licence = "synthetique", "généré par src/data.py", "", "code du projet"
    else:
        origine, auteur, url, licence = source, "à compléter", "à compléter", "à compléter"
    return pd.DataFrame({
        "fichier": [os.path.basename(s) for s in sources],
        "decoupe": ["train"] * n_train + ["val"] * n_val + ["test"] * n_test,
        "source": origine, "auteur": auteur, "url": url, "licence": licence,
    })


def masques_de_test(T, n, types, ratios, graine=GRAINE_MASQUES_TEST):
    """Masques fixes de test : {(type, ratio): (n, T, T)}. Même ordre de tirage que le notebook complet."""
    rng = np.random.default_rng(graine)
    return {(t, r): np.stack([GENERATEURS[t](T, r, rng) for _ in range(n)]) for t in types for r in ratios}


def _cle(t, r):
    return f"masques_{t}_{int(round(r * 100))}"


def sauver_jeu(X_train, X_val, X_test, masques_test, chemin=FICHIER_JEU, mode_rapide=False):
    """Écrit les trois parties du jeu et les masques de test dans un seul fichier .npz compressé."""
    os.makedirs(os.path.dirname(chemin) or ".", exist_ok=True)
    tableaux = {_cle(t, r): m.astype(np.uint8) for (t, r), m in masques_test.items()}
    np.savez_compressed(chemin, X_train=X_train, X_val=X_val, X_test=X_test,
                        mode_rapide=np.array(bool(mode_rapide)), **tableaux)
    print(f"Jeu sauvegardé dans {chemin} ({os.path.getsize(chemin) / 1e6:.1f} Mo)")


def charger_jeu(chemin=FICHIER_JEU, mode_rapide=None):
    """Relit le fichier écrit par sauver_jeu. Renvoie X_train, X_val, X_test, masques_test."""
    if not os.path.exists(chemin):
        raise FileNotFoundError(f"{chemin} introuvable : exécuter d'abord notebooks/01_donnees.ipynb.")
    d = np.load(chemin)
    if mode_rapide is not None and bool(d["mode_rapide"]) != bool(mode_rapide):
        print(f"Attention : le jeu a été préparé avec MODE_RAPIDE={bool(d['mode_rapide'])}, "
              f"ce notebook tourne avec MODE_RAPIDE={bool(mode_rapide)}.")
    masques = {}
    for cle in d.files:
        if cle.startswith("masques_"):
            _, t, r = cle.split("_")
            masques[(t, int(r) / 100)] = d[cle].astype(np.float32)
    print(f"Jeu chargé : train={len(d['X_train'])}  val={len(d['X_val'])}  test={len(d['X_test'])}  "
          f"{len(masques)} configurations de masque")
    return d["X_train"], d["X_val"], d["X_test"], masques
