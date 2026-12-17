# Fiche du modèle : inpainting de zelliges

Fiche rédigée sur le modèle des « model cards » (Mitchell et al., 2019). Les champs entre crochets sont à remplir après l'entraînement complet sur Colab ; le fichier qui fournit chaque valeur est indiqué.

## Identité

| Champ | Valeur |
|---|---|
| Nom | Inpainting de zelliges : GAN U-Net et VQ-VAE + PixelCNN, comparés à Telea |
| Auteurs | BOUHMALA Achraf, BATA Ayoub, EL BOUDOUNTI Marwan |
| Cadre | Projet étudiant, EMSI, 5e année IA & Data Science, module IA générative visuelle, 2026-2027 |
| Version | v1.0, entraînement du 17/12/2026 sur Colab (GPU T4) |
| Code | `notebooks/00_complet_colab.ipynb` (ou `notebooks/01_donnees.ipynb` à `05_demo.ipynb`), `src/` |
| Poids | `checkpoints/gan_generateur.pt`, `vqvae.pt`, `pixelcnn.pt` ; non publiés, régénérés par le notebook (27,5 min sur T4) |
| Licence | voir `docs/LICENCES.md` |

## Ce que fait le modèle

Il reçoit une image RVB de 128 × 128 pixels et un masque binaire (1 = pixel manquant). Il renvoie une image complète où seuls les pixels masqués ont été remplacés ; les pixels visibles sont recopiés tels quels. Les deux modèles appris peuvent produire plusieurs complétions différentes pour la même entrée (4 par défaut).

| Méthode | Architecture | Source de diversité |
|---|---|---|
| Telea (référence) | `cv2.inpaint`, rayon 5, sans apprentissage | aucune |
| GAN U-Net | générateur U-Net à 4 canaux d'entrée (image abîmée + masque), descente de 128 × 128 à 4 × 4, connexions directes ; discriminateur PatchGAN conditionné par le masque | dropout (p = 0,5) gardé actif dans les deux premiers blocs du décodeur |
| VQ-VAE + PixelCNN | VQ-VAE : grille latente 32 × 32, dictionnaire de 512 codes de dimension 64 mis à jour par EMA. PixelCNN gated de 12 couches, dimension 128, conditionné par un réseau non causal à convolutions dilatées qui voit tous les codes visibles (code 512 = inconnu) | tirage aléatoire de chaque code manquant selon la loi prédite (température 1,0) |

Pour le PixelCNN, une case latente est considérée inconnue dès qu'un seul de ses 4 × 4 pixels est masqué. Le modèle régénère donc un bloc un peu plus large que le trou, puis seuls les pixels masqués sont gardés dans l'image finale.

## Usage prévu

- Démonstration pédagogique de l'inpainting génératif et comparaison de trois familles de méthodes sur un même protocole.
- Exploration de plusieurs hypothèses de complétion d'un motif géométrique, par exemple pour aider à imaginer l'aspect d'un panneau de zellige avant une restauration.

## Usages hors du champ prévu

- Remplacer une expertise de restauration : les propositions sont plausibles, rien ne garantit qu'elles correspondent au motif d'origine.
- Présenter une image complétée comme une photo authentique, ou documenter l'état historique d'un monument avec elle (voir `docs/ETHIQUE.md`).
- Traiter des images en haute résolution : tout est ramené à 128 × 128.
- Traiter d'autres sujets que des zelliges (visages, paysages, documents) : les modèles n'ont vu que des motifs de zelliges.

## Données d'entraînement

Jeu Kaggle « Moroccan Zellige », 1 500 images au plus après dédoublonnage, recadrées au centre et redimensionnées en 128 × 128. Découpage 70 / 15 / 15 avec la graine 42. Augmentations pendant l'entraînement : rotations de 90° et miroir horizontal, symétries que respectent la plupart des motifs de zelliges. Masques d'entraînement tirés à chaque lot : forme carrée, irrégulière ou centrale (décalée au hasard), surface entre 5 et 45 %. Détails : `data/README.md`.

Nombre d'images : entraînement 1 050, validation 225, test 225 (sortie de la cellule 1.4).

## Entraînement

| Paramètre | GAN | VQ-VAE | PixelCNN |
|---|---|---|---|
| Époques | 60 | 60 | 60 |
| Taux d'apprentissage (Adam) | 2e-4, β = (0,5 ; 0,999) | 1e-3 | 3e-4 |
| Taille des lots | 32 | 32 | 32 |
| Perte | LSGAN + 100 × L1, L1 pondérée × 6 dans le trou | MSE de reconstruction + 0,25 × engagement | log-vraisemblance négative des codes masqués |

Graine : 42. Matériel : GPU T4 de Google Colab. Configuration complète : `configs/config.yaml`.

| Mesure | GAN | VQ-VAE + PixelCNN | Source |
|---|---|---|---|
| Paramètres (millions) | 16,66 | 7,51 | `results/tableau_couts.csv` |
| Durée d'entraînement (min) | 6,4 | 21,0 | `results/tableau_couts.csv` |
| Mémoire GPU maximale (Go) | 2,39 (valeur commune à tout le notebook) | | sortie de la cellule 6.2 |

Durée totale de l'exécution du notebook : 27 minutes.

## Évaluation

Protocole : jeu de test (15 %), 9 configurations de masque (carré, irrégulier, central × 10 %, 20 %, 40 %), masques générés une fois avec la graine 1234 et identiques pour toutes les méthodes.

Métriques :

- PSNR (dB) et SSIM sur l'image entière, plus hauts = mieux ;
- LPIPS (AlexNet), plus bas = mieux ;
- L1 moyenne sur les seuls pixels du trou, plus basse = mieux ;
- diversité : LPIPS moyen entre les paires de 4 propositions, mesuré sur 30 images de test ;
- temps d'inférence en millisecondes par image.

Résultats moyens (source : `results/tableau_par_methode.csv`) :

| Méthode | PSNR | SSIM | LPIPS | L1 trou | Diversité | ms / image |
|---|---|---|---|---|---|---|
| Telea | 18,72 | 0,776 | 0,242 | 0,212 | 0 | 10,6 |
| GAN U-Net | 19,21 | 0,781 | 0,232 | 0,201 | 0,003 | 1,6 |
| VQ-VAE + PixelCNN | 16,02 | 0,745 | 0,154 | 0,280 | 0,103 | 303 |

Selon la taille du trou (source : `results/tableau_par_ratio.csv`, figure `results/figures/effet_taille_masque.png`) : Selon le PSNR, la méthode en tête est GAN U-Net aux 3 tailles de trou. Selon le LPIPS, c'est VQ-VAE + PixelCNN aux 3 tailles de trou. Selon la L1 dans le trou, c'est GAN U-Net aux 3 tailles de trou. De 10 à 40 % de surface masquée, le PSNR baisse de 6,18 dB pour Telea, de 5,91 dB pour le GAN U-Net et de 6,11 dB pour le VQ-VAE + PixelCNN. Sur la même plage, la L1 dans le trou passe de 0,207 à 0,217 pour Telea, de 0,197 à 0,206 pour le GAN U-Net et de 0,274 à 0,287 pour le VQ-VAE + PixelCNN. L'erreur par pixel reconstruit augmente donc aussi pour les trois méthodes : la baisse du PSNR ne vient pas seulement du nombre de pixels à reconstruire.

Selon la forme du masque (source : `results/tableau_par_type_masque.csv`) : En PSNR moyen sur les trois méthodes, la forme la plus difficile est le masque irrégulier (17,64 dB, contre 18,13 dB pour le carré et 18,16 dB pour le central). Les masques irréguliers ne sont pas plus faciles que le carré central, contrairement à ce que nous attendions. À surface visée égale, leur surface réelle dépasse un peu la cible (tableau 1).

Qualité de reconstruction du VQ-VAE seul, borne haute de la seconde méthode (source : dernière ligne de `results/historique_vqvae.csv`, colonne `psnr_recon_val`, et figure `results/figures/reconstruction_vqvae.png`) : 20,19 dB.

Exemples visuels : `results/exemples/exemples_{carre,irregulier,central}_20.png`, `results/exemples/exemples_central_40.png`, `results/figures/quatre_propositions.png`. Cas d'échec : `results/figures/cas_echec.png`.

## Limites connues

- Résolution de 128 × 128 : les fines lignes de séparation entre les tesselles et les petits détails disparaissent.
- Le PSNR et le SSIM récompensent les complétions floues proches de la moyenne. Une complétion nette mais différente de l'original peut obtenir un mauvais score. Ces métriques comparent à une seule vérité, alors que plusieurs complétions peuvent être justes pour un motif symétrique.
- La diversité du GAN repose sur le dropout. Isola et al. (2017) indiquent que ce mécanisme ne produit qu'une faible variabilité ; mesure obtenue : La diversité entre les quatre propositions vaut 0,003 pour le GAN et 0,103 pour le VQ-VAE + PixelCNN. Le VQ-VAE + PixelCNN varie donc 33 fois plus que le GAN.
- Le PixelCNN prédit les codes un par un : une passe du réseau par case inconnue, multipliée par le nombre de propositions. Il est nettement plus lent que les deux autres méthodes, surtout sur processeur. Temps mesuré dans le notebook (colonne `ms_par_image`) : 10,6 ms pour Telea, 1,6 ms pour le GAN, 303 ms pour le VQ-VAE + PixelCNN, par image. Pas encore mesuré sur un Space Hugging Face, la démo n'étant pas déployée en permanence.
- Le PixelCNN avance dans l'ordre de lecture. Pour les grands trous centraux, les codes du bas du trou sont tirés en dernier ; le réseau de conditionnement voit la partie visible sous le trou, mais une incohérence avec le bord inférieur reste possible.
- Les trous d'évaluation sont des zones blanches artificielles à bords nets. Les performances sur de vraies dégradations (fissures, taches, décoloration) ne sont pas mesurées.
- Petit jeu de données (1 500 images au plus) : les motifs rares sont mal appris et risquent d'être remplacés par des motifs fréquents.
- Dans la démo, l'image chargée est redimensionnée en 128 × 128 sans recadrage préalable : une image très allongée est déformée.

## Considérations éthiques

Voir `docs/ETHIQUE.md`. Points principaux : une reconstruction ne doit jamais être présentée comme l'original ; les droits des images du jeu restent à vérifier ; le jeu ne représente qu'une partie des styles de zelliges.
