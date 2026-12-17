# Restauration de zelliges par inpainting

[![Ouvrir dans Colab](https://colab.research.google.com/assets/colab-badge.svg)](https://colab.research.google.com/github/axhraf40/ia-gen-visuelle/blob/main/notebooks/00_complet_colab.ipynb)

Projet 1 du module d'IA générative visuelle, EMSI, 5e année IA & Data Science, 2026-2027.

Le modèle reçoit une photo de zellige abîmée, avec une zone manquante, et propose quatre façons cohérentes de la compléter. Nous comparons trois méthodes sur les mêmes images et les mêmes trous :

| Méthode | Principe | Plusieurs propositions ? |
|---|---|---|
| Telea (OpenCV) | propage les couleurs des bords vers l'intérieur du trou, sans apprentissage | non, résultat déterministe |
| GAN U-Net | générateur U-Net (image + masque, 4 canaux) entraîné contre un discriminateur PatchGAN, perte LSGAN + 100 × L1 | oui, le dropout reste actif à l'inférence |
| VQ-VAE + PixelCNN | le VQ-VAE traduit l'image en une grille 32 × 32 de codes (dictionnaire de 512) ; un PixelCNN conditionnel tire les codes manquants un par un | oui, chaque tirage donne une complétion différente |

Les masques ont trois formes (carré placé au hasard, traits de pinceau irréguliers, carré central) et trois tailles (10 %, 20 % et 40 % de l'image). Cette grille de 9 configurations sert à mesurer l'effet de la taille de la zone manquante.


![Démo Gradio : zone peinte sur une image de test et quatre propositions du VQ-VAE + PixelCNN](results/colab_t4/figures/demo_gradio_colab.jpg)

*Démo Gradio lancée depuis Colab (GPU T4) : on peint la zone abîmée, on clique sur « Restaurer », on obtient quatre propositions.*

![Exemples d'images du jeu Moroccan Zellige après prétraitement](results/colab_t4/figures/apercu_donnees.png)

*Jeu Kaggle Moroccan Zellige : 1 500 images en 128 × 128 (train 1 050, validation 225, test 225).*

![Les 9 masques de test](results/colab_t4/figures/masques.png)

*Masques carrés, irréguliers et centraux à 10 %, 20 % et 40 % de l'image.*

## Résultats principaux

Les valeurs ci-dessous viennent de l'exécution complète du notebook (dossier `results/`). Un test de contrôle sur CPU avec des motifs synthétiques (`results/test_controle_cpu/`) avait d'abord validé le code ; il n'entre pas dans ces tableaux.

Moyennes sur les 9 configurations de masque (source : `results/colab_t4/tableau_par_methode.csv`) :

| Méthode | PSNR (dB) ↑ | SSIM ↑ | LPIPS ↓ | L1 dans le trou ↓ | Diversité | ms / image |
|---|---|---|---|---|---|---|
| Telea (OpenCV) | 18,72 | 0,776 | 0,242 | 0,212 | 0 | 10,6 |
| GAN U-Net | 19,21 | 0,781 | 0,232 | 0,201 | 0,003 | 1,6 |
| VQ-VAE + PixelCNN | 16,02 | 0,745 | 0,154 | 0,280 | 0,103 | 303 |

Coûts (source : `results/colab_t4/tableau_couts.csv` et cellule 6.2 du notebook) :

| Méthode | Paramètres (M) | Entraînement (min, GPU T4) |
|---|---|---|
| Telea (OpenCV) | 0 | 0 |
| GAN U-Net | 16,66 | 6,4 |
| VQ-VAE + PixelCNN | 7,51 | 21,0 |

Mémoire GPU maximale : 2,39 Go (sortie de la cellule 6.2).

Effet de la taille du trou (source : `results/colab_t4/tableau_par_ratio.csv`) : Selon le PSNR, la méthode en tête est GAN U-Net aux 3 tailles de trou. Selon le LPIPS, c'est VQ-VAE + PixelCNN aux 3 tailles de trou. Selon la L1 dans le trou, c'est GAN U-Net aux 3 tailles de trou. L'écart de PSNR entre la meilleure méthode apprise et Telea vaut +0,30 dB à 10 % (GAN U-Net) et +0,57 dB à 40 % (GAN U-Net). Il augmente avec la taille du trou, comme nous l'attendions.

Forme du masque (source : `results/colab_t4/tableau_par_type_masque.csv`) : En PSNR moyen sur les trois méthodes, la forme la plus difficile est le masque irrégulier (17,64 dB, contre 18,13 dB pour le carré et 18,16 dB pour le central). Les masques irréguliers ne sont pas plus faciles que le carré central, contrairement à ce que nous attendions. À surface visée égale, leur surface réelle dépasse un peu la cible (tableau 1).

Diversité et temps de calcul : La diversité entre les quatre propositions vaut 0,003 pour le GAN et 0,103 pour le VQ-VAE + PixelCNN. Le VQ-VAE + PixelCNN varie donc 33 fois plus que le GAN. Le GAN compte 16,66 millions de paramètres, le VQ-VAE + PixelCNN 7,51 millions. Durée d'entraînement : 6,4 min pour le GAN, 21,0 min pour le VQ-VAE + PixelCNN (les deux étapes). Une complétion prend en moyenne 10,6 ms avec Telea, 1,6 ms avec le GAN et 303 ms avec le VQ-VAE + PixelCNN, soit environ 187 fois le temps du GAN.

Figures produites par le notebook :

![PSNR, SSIM et LPIPS selon la surface masquée](results/colab_t4/figures/effet_taille_masque.png)

*PSNR, SSIM et LPIPS selon la surface masquée (`results/colab_t4/figures/effet_taille_masque.png`).*

![quatre complétions de la même image par le GAN et par le PixelCNN](results/colab_t4/figures/quatre_propositions.png)

*Quatre complétions de la même image par le GAN et par le PixelCNN (`results/colab_t4/figures/quatre_propositions.png`).*

![comparaison des trois méthodes sur le cas le plus difficile (trou central de 40 %)](results/colab_t4/exemples/exemples_central_40.png)

*Comparaison des trois méthodes sur le cas le plus difficile (trou central de 40 %) (`results/colab_t4/exemples/exemples_central_40.png`).*

![les quatre images où le PixelCNN s'éloigne le plus de l'original](results/colab_t4/figures/cas_echec.png)

*Les quatre images où le PixelCNN s'éloigne le plus de l'original (`results/colab_t4/figures/cas_echec.png`).*

Le PSNR et le SSIM favorisent une réponse moyenne et floue. Une complétion nette mais différente de l'original peut obtenir un score plus bas qu'une tache grise. Lisez ces chiffres avec le LPIPS et les exemples visuels.

## Structure du dépôt

```text
.
├── README.md
├── requirements.txt
├── notebooks/
│   ├── README.md                 # ordre et rôle des notebooks
│   ├── 00_complet_colab.ipynb    # tout le projet en un seul notebook, exécutable sur Colab
│   ├── 01_donnees.ipynb          # téléchargement, nettoyage, découpage, masques de test
│   ├── 02_baseline_telea.ipynb   # méthode de référence OpenCV (Telea)
│   ├── 03_modeles.ipynb          # entraînement GAN, VQ-VAE, PixelCNN
│   ├── 04_evaluation.ipynb       # métriques, tableaux, figures
│   └── 05_demo.ipynb             # démo Gradio
├── src/            # code extrait du notebook
│   ├── config.py   # hyperparamètres (dict CFG), graine, appareil
│   ├── data.py     # chargement, recadrage 128 × 128, dédoublonnage MD5
│   ├── masks.py    # masques carrés, irréguliers, centraux
│   ├── models.py   # U-Net, PatchGAN, VQ-VAE, PixelCNN gated conditionnel
│   ├── train.py    # boucles d'entraînement
│   ├── inpaint.py  # Telea, complétion GAN, complétion VQ-VAE + PixelCNN
│   ├── metrics.py  # PSNR, SSIM, LPIPS, L1 dans le trou, diversité
│   ├── jeu.py         # préparation et sauvegarde du jeu (notebooks 01 à 05)
│   ├── checkpoints.py # configuration d'entraînement, chargement des poids
│   └── evaluation.py  # boucle d'évaluation, tableaux, figure d'exemples
├── configs/config.yaml   # configuration utilisée pour les résultats
├── data/
│   ├── README.md               # fiche des données
│   ├── telecharger_donnees.py  # téléchargement via kagglehub
│   └── sources.csv             # une ligne par image : découpage, auteur, URL, licence
├── results/        # tableaux CSV, figures, exemples
│   └── test_controle_cpu/   # exécution de contrôle sur CPU (motifs synthétiques)
├── demo/
│   ├── app.py      # démo Gradio (compatible Hugging Face Spaces)
│   └── video/      # courte vidéo de présentation (brag.mp4)
├── report/         # rapport (.docx et .pdf)
├── presentation/   # support de soutenance (.pptx)
└── docs/
    ├── GUIDE_DEPLOIEMENT.md   # aussi en Word : Guide_Deploiement_Inpainting_Zelliges.docx
    ├── LICENCES.md
    ├── FICHE_MODELE.md
    └── ETHIQUE.md
```

Les images brutes (`data/brut/`) et les poids (`checkpoints/`) ne sont pas versionnés. Les poids ne sont pas publiés : le notebook `00_complet_colab.ipynb` les régénère en 27,5 minutes environ sur un T4.

## Données

Jeu Kaggle « Moroccan Zellige » (environ 1 560 fichiers, 37,5 Mo), réduit à 1 500 images au plus, recadrées en carré puis redimensionnées en 128 × 128. Découpage 70 / 15 / 15 (entraînement, validation, test). Détails et licences : [data/README.md](data/README.md) et [docs/LICENCES.md](docs/LICENCES.md).

## Exécuter le projet

Le plus simple : cliquez sur le badge « Open in Colab », choisissez un GPU T4 (Exécution > Modifier le type d'exécution), renseignez la source des données dans la cellule 1.1, puis Exécution > Tout exécuter. Durée estimée : 35 à 45 minutes sur T4, à confirmer.

Le même travail existe aussi en cinq notebooks numérotés (`01_donnees` à `05_demo`), à exécuter dans l'ordre. Leur rôle et la façon de garder les fichiers entre deux notebooks dans Colab sont décrits dans [notebooks/README.md](notebooks/README.md).

Toutes les étapes (Colab, Kaggle, GitHub, Hugging Face Spaces, dépannage) sont dans [docs/GUIDE_DEPLOIEMENT.md](docs/GUIDE_DEPLOIEMENT.md).

## Installation locale

Python 3.10 ou plus récent.

```bash
git clone https://github.com/axhraf40/ia-gen-visuelle.git
cd ia-gen-visuelle
python3 -m venv venv
source venv/bin/activate          # Windows : venv\Scripts\Activate.ps1
pip install -r requirements.txt
```

Pour télécharger les images :

```bash
python data/telecharger_donnees.py --dataset <auteur>/<nom-du-jeu>
```

## Lancer la démo

Copiez `gan_generateur.pt`, `vqvae.pt` et `pixelcnn.pt` (produits par le notebook) dans `checkpoints/`, puis :

```bash
python demo/app.py
```

Ouvrez http://127.0.0.1:7860, chargez une image, peignez la zone abîmée au pinceau, choisissez une méthode et cliquez sur Restaurer.

Démo en ligne : pas de Space permanent. Le notebook `05_demo.ipynb` lance Gradio avec un lien public temporaire (`share=True`), valable 72 heures ; le guide de déploiement explique comment publier un Space Hugging Face.

Les propositions sont des reconstructions plausibles, pas l'état d'origine du zellige. Voir [docs/ETHIQUE.md](docs/ETHIQUE.md).

## Documentation

- [Guide de déploiement](docs/GUIDE_DEPLOIEMENT.md)
- [Fiche du modèle](docs/FICHE_MODELE.md)
- [Licences](docs/LICENCES.md)
- [Réflexion éthique](docs/ETHIQUE.md)

## Équipe

- BOUHMALA Achraf
- BATA Ayoub
- EL BOUDOUNTI Marwan

École Marocaine des Sciences de l'Ingénieur (EMSI), module IA générative visuelle, année 2026-2027.
