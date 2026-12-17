# results/

Ce dossier est rempli par le notebook (parties 6.1 à 6.8) :

- `resultats_complets.csv` : une ligne par méthode, forme et taille de masque ;
- `tableau_par_methode.csv`, `tableau_par_ratio.csv`, `tableau_par_type_masque.csv`, `tableau_couts.csv` : tableaux du rapport ;
- `historique_*.csv` : pertes et métriques par époque ;
- `figures/` : aperçu des données, masques, reconstruction VQ-VAE, effet de la taille du masque, courbes, quatre propositions, cas d'échec ;
- `exemples/` : comparaisons des trois méthodes.

Avec les notebooks numérotés, `02_baseline_telea.ipynb` écrit aussi `resultats_telea.csv`, `03_modeles.ipynb` écrit `durees_entrainement.json` et les historiques, et `04_evaluation.ipynb` écrit le reste.

Après l'exécution sur Colab, téléchargez `resultats_projet.zip` et décompressez-le ici.

## Contenu actuel

- `colab_t4/` : exécution complète du 17/12/2026 sur Colab (GPU Tesla T4), 1 500 images du jeu Kaggle `anassiguedmi/moroccan-zellige` (train 1 050, val 225, test 225). Entraînement total 27,5 min, mémoire GPU maximale 2,39 Go (`infos.json`). `figures/demo_gradio_colab.jpg` est une capture de la démo lancée depuis cette exécution.
- `test_controle_cpu/` : premier test du code sur processeur avec des motifs synthétiques (section 3.7 du rapport).
