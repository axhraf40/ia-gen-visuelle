# Licences

Ce fichier recense les droits qui s'appliquent au code, aux données, aux poids et aux bibliothèques du projet. Les points marqués « à vérifier » doivent être contrôlés avant la remise et avant toute publication de la démo.

## Code du projet

Le code de ce dépôt (`notebooks/`, `src/`, `demo/`, `data/telecharger_donnees.py`) a été écrit par l'équipe dans le cadre du module d'IA générative visuelle de l'EMSI.

Licence proposée : MIT [à confirmer par l'équipe et l'encadrant ; ajouter alors un fichier `LICENSE` à la racine]. Le règlement de l'école peut fixer d'autres règles sur la propriété des travaux étudiants : à vérifier.

Les architectures reprennent des publications connues, citées dans le rapport :

- Telea, « An Image Inpainting Technique Based on the Fast Marching Method », Journal of Graphics Tools, 2004 (implémentation d'OpenCV) ;
- Isola et al., « Image-to-Image Translation with Conditional Adversarial Networks » (pix2pix), CVPR 2017 : U-Net, PatchGAN, perte L1 + adversaire, dropout comme source d'aléa ;
- Mao et al., « Least Squares Generative Adversarial Networks », ICCV 2017 ;
- van den Oord et al., « Neural Discrete Representation Learning » (VQ-VAE), NeurIPS 2017 ;
- van den Oord et al., « Conditional Image Generation with PixelCNN Decoders » (PixelCNN gated), NeurIPS 2016 ;
- Zhang et al., « The Unreasonable Effectiveness of Deep Features as a Perceptual Metric » (LPIPS), CVPR 2018.

Le code a été écrit pour ce projet ; aucun fichier n'a été copié depuis les dépôts de ces articles.

## Données

| Élément | Licence | Statut |
|---|---|---|
| Jeu Kaggle « Moroccan Zellige » (`anassiguedmi/moroccan-zellige`) | ODbL (Open Database License) | vérifié sur la page Kaggle |
| Photos individuelles du jeu | dépend de leur origine ; colonnes `auteur`, `url`, `licence` de `data/sources.csv` | à vérifier image par image si le jeu ne fixe pas une licence commune |
| Motifs synthétiques (`SOURCE_DONNEES = "synthetique"`) | générés par notre code, même licence que le code | aucun droit tiers |

Points à contrôler sur la page Kaggle :

1. La licence autorise-t-elle l'usage pour l'entraînement d'un modèle ?
2. Autorise-t-elle la reproduction de vignettes dans un rapport et sur une démo publique ?
3. Le jeu indique-t-il l'origine des photos ? Un jeu qui rassemble des images trouvées sur le web sans citer leurs auteurs ne garantit pas qu'elles soient libres de droits, même si sa licence Kaggle est ouverte.

Les images brutes ne sont pas redistribuées dans ce dépôt (`data/brut/` est exclu par `.gitignore`).

## Poids des modèles

Les fichiers `checkpoints/gan_generateur.pt`, `vqvae.pt` et `pixelcnn.pt` sont appris à partir des images du jeu. Leur diffusion (Hugging Face, Release GitHub) suit en pratique les conditions de la licence des données. Si la licence du jeu interdit l'usage commercial, indiquez-le sur la page du dépôt de poids et dans la fiche du modèle.

## Bibliothèques utilisées

Licences relevées sur les pages officielles des projets [à revérifier pour les versions installées, avec `pip show <paquet>`] :

| Bibliothèque | Usage dans le projet | Licence |
|---|---|---|
| PyTorch (`torch`) | réseaux et entraînement | BSD 3 clauses |
| torchvision | dépendance de LPIPS (AlexNet) | BSD 3 clauses |
| NumPy | tableaux | BSD 3 clauses |
| pandas | tableaux de résultats | BSD 3 clauses |
| OpenCV (`opencv-python-headless`) | inpainting Telea, masques | Apache 2.0 (OpenCV 4.5 et plus) ; le paquet pip est sous MIT |
| scikit-image | PSNR, SSIM | BSD 3 clauses |
| Matplotlib | figures | licence Matplotlib (inspirée de la PSF) |
| Pillow | lecture et redimensionnement des images | MIT-CMU (HPND) |
| lpips | métrique LPIPS | BSD 2 clauses |
| Gradio | démo interactive | Apache 2.0 |
| kagglehub | téléchargement des données | Apache 2.0 |

Poids pré-entraînés utilisés par LPIPS : AlexNet de torchvision (entraîné sur ImageNet, distribué sous BSD 3 clauses avec torchvision) et couches linéaires du dépôt LPIPS (BSD 2 clauses). Ces poids servent seulement à mesurer la qualité, pas à générer les complétions.

## Services

- Google Colab, Kaggle Notebooks et Hugging Face Spaces sont utilisés selon leurs conditions d'utilisation respectives. Les offres gratuites n'offrent aucune garantie de disponibilité.
- Hugging Face Spaces : la démo publique affiche des vignettes de zelliges seulement si l'utilisateur en charge une ou si des exemples sont fournis dans `results/exemples/`. Ne publiez ces exemples que si la licence du jeu le permet.
