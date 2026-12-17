# Fiche des données

## Source

Jeu Kaggle « Moroccan Zellige », recommandé par le sujet du cours. Identifiant Kaggle : `<auteur>/<nom-du-jeu>` [à compléter : partie de l'URL `https://www.kaggle.com/datasets/<auteur>/<nom-du-jeu>`].

- Taille annoncée par le sujet : environ 1 560 fichiers, 37,5 Mo.
- Nombre de fichiers image réellement trouvés : [à compléter après exécution, sortie de la cellule 1.3].
- Nombre d'images après dédoublonnage : 1 500 (sortie de la cellule 1.3, ligne « Jeu final »).
- Date du téléchargement : [à compléter].
- Version du jeu sur Kaggle : [à compléter, onglet « Data » de la page du jeu].

## Téléchargement

Le script `telecharger_donnees.py` télécharge le jeu avec `kagglehub` et copie les images dans `data/brut/`, dossier exclu de Git :

```bash
pip install kagglehub
python data/telecharger_donnees.py --dataset <auteur>/<nom-du-jeu>
```

Si Kaggle demande une authentification, définissez `KAGGLE_USERNAME` et `KAGGLE_KEY` (valeurs du fichier `kaggle.json` obtenu dans Settings > API > Create New Token sur Kaggle), ou placez `kaggle.json` dans `~/.kaggle/`. Ne versionnez jamais ce fichier.

Dans Colab, le notebook fait ce téléchargement lui-même (cellules 1.1 et 1.3). Le guide `docs/GUIDE_DEPLOIEMENT.md` décrit les autres sources possibles : archive zip, Google Drive, motifs synthétiques.

## Prétraitement (cellule 1.2, `src/data.py`)

1. Parcours récursif du dossier ; seuls les fichiers `.jpg`, `.jpeg`, `.png`, `.bmp` et `.webp` sont gardés. Les fichiers illisibles sont ignorés et signalés.
2. Conversion en RVB.
3. Recadrage centré au carré (côté = plus petite dimension), puis redimensionnement bicubique en 128 × 128.
4. Dédoublonnage : hachage MD5 de l'image réduite sous-échantillonnée d'un pixel sur 4. Seuls les doublons exacts à cette échelle sont retirés ; deux photos presque identiques prises sous des angles différents restent toutes les deux.
5. Mélange avec la graine 42, puis conservation de 1 500 images au plus (`CFG["max_images"]`).

Le recadrage centré coupe les bords des photos rectangulaires. Sur une photo de mur large, une partie du motif est perdue.

## Découpage (cellule 1.4)

| Partie | Proportion | Nombre d'images |
|---|---|---|
| Entraînement | 70 % | 1 050 |
| Validation | 15 % | 225 |
| Test | 15 % | 225 |

Le découpage se fait après le mélange aléatoire, sur les images déjà dédoublonnées. La colonne `decoupe` de `sources.csv` indique la partie de chaque image.

Les masques de test sont générés une seule fois (graine 1234), pour chacune des 9 configurations (3 formes × 3 tailles). Toutes les méthodes sont évaluées sur les mêmes trous. Les masques d'entraînement sont tirés au hasard à chaque lot, avec une surface continue entre 5 et 45 %.

## Fichier `sources.csv`

Une ligne par image retenue :

| Colonne | Contenu |
|---|---|
| `fichier` | nom du fichier d'origine |
| `decoupe` | `train`, `val` ou `test` |
| `source` | `kaggle:<auteur>/<nom-du-jeu>`, `zip`, `drive` ou `synthetique` |
| `auteur` | à compléter |
| `url` | à compléter |
| `licence` | à compléter |

Le notebook remplit les trois dernières colonnes avec « à compléter ». Il faut les renseigner à partir de la page Kaggle du jeu, et, si le jeu regroupe des photos d'origines diverses, à partir des sources indiquées par son auteur.

## Licences à vérifier

- Licence du jeu sur Kaggle : [à compléter, champ « License » de la page du jeu].
- Le sujet demande des images libres de droits. Un jeu publié sur Kaggle peut contenir des photos récupérées sur le web dont l'auteur n'a pas donné son accord. Si la page du jeu ne précise pas l'origine des photos, notez-le dans `sources.csv` et dans le rapport.
- Les images ne sont pas redistribuées dans ce dépôt. Seules apparaissent des vignettes 128 × 128 dans les figures de `results/`, à des fins d'illustration pédagogique. Retirez une figure si la licence du jeu l'interdit.

Voir aussi `docs/LICENCES.md` et `docs/ETHIQUE.md`.

## Biais connus du jeu

- Les zones manquantes sont artificielles : un trou blanc à bords nets. Les vraies dégradations (fissures, salissures, carreaux décolorés) ne ressemblent pas à ces masques, et le jeu ne permet pas d'évaluer les modèles sur elles.
- Les motifs, palettes, éclairages et lieux représentés ne couvrent sans doute pas toute la diversité des zelliges marocains. [À compléter après inspection de `results/figures/apercu_donnees.png` : types de motifs dominants, part de photos en gros plan ou de murs entiers.]
- Les modèles apprennent les motifs fréquents du jeu ; un motif rare sera complété avec des formes vues plus souvent.
