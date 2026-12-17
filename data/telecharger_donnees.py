"""Télécharge le jeu de zelliges depuis Kaggle et copie les images dans data/brut/.

Utilisation (depuis la racine du dépôt) :
    pip install kagglehub
    python data/telecharger_donnees.py --dataset <auteur>/<nom-du-jeu>

L'identifiant <auteur>/<nom-du-jeu> est la fin de l'adresse de la page du jeu :
https://www.kaggle.com/datasets/<auteur>/<nom-du-jeu>

Authentification, si Kaggle la demande : définir KAGGLE_USERNAME et KAGGLE_KEY,
ou placer kaggle.json (Kaggle > Settings > API > Create New Token) dans ~/.kaggle/.
"""
import argparse
import os
import shutil
import sys

EXTENSIONS = (".jpg", ".jpeg", ".png", ".bmp", ".webp")
DOSSIER_DEFAUT = os.path.join(os.path.dirname(os.path.abspath(__file__)), "brut")

AIDE_SANS_DATASET = """\
Aucun jeu indiqué. Trois possibilités :

1. Avec kagglehub :
     python data/telecharger_donnees.py --dataset <auteur>/<nom-du-jeu>
   L'identifiant se lit dans l'adresse de la page Kaggle du jeu « Moroccan Zellige ».

2. À la main : sur la page Kaggle du jeu, bouton Download, puis décompresser
   l'archive dans data/brut/ (les sous-dossiers sont acceptés).

3. Dans Colab : laisser le notebook télécharger les données (cellules 1.1 et 1.3),
   ou choisir SOURCE_DONNEES = "synthetique" pour tester sans données.
"""


def lister_images(dossier):
    fichiers = []
    for racine, _, noms in os.walk(dossier):
        fichiers += [os.path.join(racine, n) for n in noms if n.lower().endswith(EXTENSIONS)]
    return sorted(fichiers)


def copier_images(source, cible):
    """Copie les images de source vers cible en gardant l'arborescence relative."""
    fichiers = lister_images(source)
    total = 0
    for f in fichiers:
        dest = os.path.join(cible, os.path.relpath(f, source))
        os.makedirs(os.path.dirname(dest), exist_ok=True)
        shutil.copy2(f, dest)
        total += os.path.getsize(f)
    return len(fichiers), total


def main():
    parser = argparse.ArgumentParser(description="Téléchargement du jeu de zelliges (Kaggle).")
    parser.add_argument("--dataset", default="",
                        help="identifiant Kaggle <auteur>/<nom-du-jeu>")
    parser.add_argument("--sortie", default=DOSSIER_DEFAUT,
                        help="dossier de destination (défaut : data/brut/)")
    parser.add_argument("--sans-copie", action="store_true",
                        help="laisser les fichiers dans le cache de kagglehub et afficher son chemin")
    args = parser.parse_args()

    if not args.dataset:
        print(AIDE_SANS_DATASET)
        return 1
    if args.dataset.startswith("http"):
        print("Donnez seulement <auteur>/<nom-du-jeu>, sans https://www.kaggle.com/datasets/ devant.")
        return 1

    try:
        import kagglehub
    except ImportError:
        print("kagglehub n'est pas installé. Lancez : pip install kagglehub")
        return 1

    print(f"Téléchargement de {args.dataset} ...")
    try:
        cache = kagglehub.dataset_download(args.dataset)
    except Exception as e:  # identifiant faux, accès refusé (401/403), pas de réseau
        print("Échec du téléchargement :", e)
        print("Vérifiez l'identifiant, la connexion, et KAGGLE_USERNAME / KAGGLE_KEY "
              "(ou ~/.kaggle/kaggle.json). Certains jeux demandent d'accepter leurs "
              "conditions sur la page Kaggle avant le téléchargement.")
        return 1

    print("Fichiers téléchargés dans le cache :", cache)
    if args.sans_copie:
        print(f"{len(lister_images(cache))} images trouvées. Indiquez ce chemin comme dossier des images.")
        return 0

    n, octets = copier_images(cache, args.sortie)
    if n == 0:
        print("Aucune image (.jpg, .png, ...) trouvée dans le jeu téléchargé.")
        return 1
    print(f"{n} images copiées dans {args.sortie} ({octets / 1e6:.1f} Mo).")
    print("Pensez à compléter data/sources.csv (auteur, URL, licence) et data/README.md.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
