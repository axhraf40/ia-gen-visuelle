# notebooks/

Le projet existe sous deux formes :

- `00_complet_colab.ipynb` : tout le projet dans un seul notebook, de l'installation à la démo. C'est la version qui a produit les résultats de `results/colab_t4/`.
- `01` à `05` : le même travail découpé en cinq étapes. Ces notebooks importent le code de `src/` au lieu de le recopier.

## Ordre et rôle des notebooks numérotés

| Ordre | Notebook | Rôle | Lit | Écrit | GPU |
|---|---|---|---|---|---|
| 1 | `01_donnees.ipynb` | téléchargement Kaggle (`anassiguedmi/moroccan-zellige`), nettoyage, 128 × 128, découpage 70/15/15, fiche des sources, masques de test fixes | images Kaggle | `data/jeu_128.npz`, `data/sources.csv`, `results/figures/apercu_donnees.png`, `results/figures/masques.png` | non |
| 2 | `02_baseline_telea.ipynb` | méthode de référence OpenCV (Telea) sur le jeu de test, métriques | `data/jeu_128.npz` | `results/resultats_telea.csv`, `results/figures/essai_telea.png` | non |
| 3 | `03_modeles.ipynb` | entraînement du GAN U-Net, puis du VQ-VAE, puis du PixelCNN | `data/jeu_128.npz` | `checkpoints/*.pt`, `checkpoints/config_entrainement.json`, `results/historique_*.csv`, `results/durees_entrainement.json`, `results/figures/reconstruction_vqvae.png` | oui (T4) |
| 4 | `04_evaluation.ipynb` | évaluation complète des trois méthodes : mêmes métriques, tableaux et figures que la partie 6 du notebook complet | jeu, checkpoints, historiques | `results/resultats_complets.csv`, `results/tableau_*.csv`, `results/infos.json`, `results/figures/`, `results/exemples/` | conseillé |
| 5 | `05_demo.ipynb` | démo Gradio (`demo/app.py`) avec lien public, 4 propositions par image | checkpoints | lien `https://xxxx.gradio.live` | conseillé |

Les notebooks s'exécutent dans cet ordre. Le notebook 02 est indépendant de 03 : il peut être sauté si seule la comparaison finale compte, car le notebook 04 évalue aussi Telea.

## Exécution dans Colab

1. Ouvrir le notebook depuis GitHub (badge en tête de chaque notebook, ou **Fichier > Importer un notebook**, onglet **GitHub**).
2. **Exécution > Modifier le type d'exécution > GPU T4** pour les notebooks 03, 04 et 05.
3. Dans la cellule de préparation, renseigner `URL_DEPOT` avec l'adresse du dépôt. La cellule clone le dépôt, se place à sa racine et ajoute `src/` aux imports.
4. **Exécution > Tout exécuter**.

## Persistance des fichiers entre notebooks

Chaque notebook écrit ses fichiers dans le dossier du dépôt (`data/`, `checkpoints/`, `results/`) et le suivant les relit au même endroit.

- En local (Jupyter, VS Code) ou sur une même machine : rien à faire.
- Dans Colab, chaque notebook ouvert a sa propre machine, effacée à la fin de la session. Pour enchaîner les notebooks, mettre `UTILISER_DRIVE = True` dans la cellule de préparation de chaque notebook. Le dépôt est alors cloné une fois dans `MyDrive/inpainting_zelliges`, et tous les fichiers produits y restent. Cette option est désactivée par défaut.
- Sans Drive, utiliser `00_complet_colab.ipynb`, qui fait tout dans une seule session.

Les fichiers `data/jeu_128.npz` et `checkpoints/` ne sont pas versionnés (voir `.gitignore`).

## Mode rapide

`MODE_RAPIDE = True` (ou la variable d'environnement `MODE_RAPIDE=1`) réduit le jeu à 120 images et les entraînements à quelques époques, pour vérifier la chaîne en quelques minutes. Il faut la même valeur dans les notebooks 01 à 04. Le notebook 03 enregistre le mode dans `checkpoints/config_entrainement.json`, que les notebooks 04 et 05 relisent pour recréer les modèles avec les bonnes tailles. Les chiffres obtenus en mode rapide ne servent pas pour le rapport.

## Code utilisé

| Module | Contenu |
|---|---|
| `src/jeu.py` | source des images, découpage, fiche des sources, masques de test, sauvegarde et chargement de `data/jeu_128.npz` |
| `src/checkpoints.py` | configuration d'entraînement, chargement des poids |
| `src/evaluation.py` | méthodes à comparer, boucle d'évaluation, tableaux, figure d'exemples |
| `src/train.py`, `src/models.py`, `src/inpaint.py`, `src/metrics.py`, `src/masks.py`, `src/data.py` | code extrait du notebook complet |
