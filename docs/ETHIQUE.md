# Réflexion éthique

Le projet complète des images de zelliges abîmées. Les risques viennent moins de la technique que de l'usage des images produites : un motif inventé par un modèle peut finir dans un dossier de restauration, sur un mur ou dans une archive comme s'il était authentique. Ce document décrit les risques que nous avons identifiés et ce que le projet fait, ou devrait faire, pour chacun.

## 1. Faire passer une reconstruction pour l'original

Le zellige est un savoir-faire transmis par les maâlems, et chaque panneau ancien porte les choix de l'artisan qui l'a posé : motif, palette, irrégularités de la découpe. Quand une partie a disparu, personne ne sait avec certitude ce qu'elle contenait. Nos modèles ne le savent pas davantage. Ils produisent des complétions qui ressemblent aux motifs du jeu d'entraînement, et le PixelCNN en propose quatre différentes pour la même zone : aucune n'est « la bonne ».

Le risque concret : une complétion convaincante est reprise dans un relevé, un rapport de restauration ou une reproduction, et des personnes la prennent plus tard pour un témoignage de l'état d'origine. La charte de Venise (1964), texte de référence de la restauration du patrimoine, demande que les parties ajoutées se distinguent de l'original et que la restauration s'arrête là où commence l'hypothèse.

Ce que fait le projet :

- la démo affiche en titre que les propositions sont des reconstructions plausibles et non l'original ;
- elle montre toujours plusieurs propositions côte à côte, ce qui rappelle que la zone manquante a plusieurs réponses possibles ;
- l'encadré « Entrée vue par le modèle » montre la zone qui a été inventée.

Ce qu'il faudrait ajouter pour un usage réel :

- marquer chaque image produite comme reconstruction : mention visible dans un coin de l'image, métadonnées (champ EXIF `ImageDescription` ou XMP) indiquant la méthode, la date et la zone complétée ;
- fournir le masque avec l'image, pour que l'on sache toujours quels pixels viennent du modèle ;
- dans le rapport et la soutenance, présenter les exemples avec l'original à côté et la mention « reconstruction ».

Un outil comme celui-ci peut aider un restaurateur à comparer des hypothèses. La décision de ce qui est posé sur un mur revient à l'artisan et aux responsables du monument, appuyés sur des sources (photos anciennes, panneaux voisins du même atelier), pas sur un tirage aléatoire.

## 2. Droits des images

Le sujet demande des images libres de droits. Le jeu Kaggle utilisé n'a pas encore été vérifié sur ce point (voir `docs/LICENCES.md`). Deux questions restent ouvertes :

- les photographes ont-ils accepté que leurs photos servent à entraîner un modèle et apparaissent dans un rapport public ?
- certains panneaux photographiés se trouvent dans des lieux privés ou des monuments dont l'image peut être soumise à autorisation.

Mesures prises : les images brutes ne sont pas versionnées dans le dépôt, `data/sources.csv` prévoit une ligne par image avec auteur, URL et licence, et les figures n'utilisent que des vignettes 128 × 128. Avant la remise, il faut remplir ces colonnes ou écrire clairement dans le rapport que l'origine des photos n'est pas documentée par le jeu.

Les poids appris contiennent une trace statistique des images d'entraînement. Un modèle entraîné sur un petit jeu peut recopier des morceaux de motifs vus. Si la licence des données interdit la redistribution, les poids ne doivent pas être publiés non plus.

## 3. Biais du jeu de données

Un jeu de 1 500 images au plus ne couvre pas la variété des zelliges du Maroc : styles de Fès, de Meknès, de Tétouan ou de Marrakech, époques, palettes, état de conservation. Les modèles complètent un trou avec les formes qu'ils ont vues le plus souvent. Sur un motif rare, ils remplaceront la géométrie d'origine par une géométrie plus courante. Appliqué à grande échelle, cet effet uniformiserait les restaurations autour des styles les mieux photographiés.

À vérifier dans `results/figures/apercu_donnees.png` et à décrire dans le rapport : types de motifs dominants, part de gros plans et de murs entiers, lieux représentés si le jeu les indique. La figure `results/figures/cas_echec.png` montre les images où le PixelCNN s'éloigne le plus de l'original ; regarder si ce sont des motifs rares du jeu.

Les masques d'évaluation sont des trous blancs à bords nets. Les vraies dégradations (carreaux fissurés, décolorés, salis) ont un autre aspect, et nos chiffres ne disent rien de la qualité sur ces cas.

## 4. Impact énergétique

Tout l'entraînement tient sur un GPU T4, dont la puissance maximale annoncée par NVIDIA est de 70 W. Avec la durée estimée de 35 à 45 minutes, la consommation du GPU seul serait de l'ordre de 0,05 kWh par entraînement complet (70 W × 0,75 h). C'est une estimation avant exécution : il faut la recalculer avec la durée réelle de `results/tableau_couts.csv` (colonne `entrainement_min`), et elle ignore le processeur, la mémoire et le refroidissement du centre de données.

Consommation recalculée : 0,032 kWh pour l'entraînement complet (70 W × 27,5 min d'entraînement d'après `results/tableau_couts.csv`, GPU seul).

Les postes qui pèsent le plus dans ce projet sont les exécutions répétées pendant la mise au point. Pour les limiter :

- tester le code avec `MODE_RAPIDE = True` (quelques minutes, petit modèle) avant tout entraînement complet ;
- sauvegarder les poids (Drive, Hugging Face) pour ne pas réentraîner après une coupure de session ;
- en démo, préférer le GAN pour les essais répétés : une seule passe du réseau par proposition, alors que le PixelCNN en fait une par case latente inconnue.

## 5. Usage détourné

L'inpainting sert aussi à effacer un élément d'une photo ou à fabriquer une fausse image. Notre modèle travaille en 128 × 128 sur des motifs de zelliges seulement, ce qui limite ce risque en pratique. Le même code entraîné sur d'autres images ferait de la retouche générale ; la fiche du modèle exclut ces usages.

## Engagements pour la remise

- [ ] Licence du jeu vérifiée et reportée dans `docs/LICENCES.md`.
- [ ] Colonnes `auteur`, `url`, `licence` de `data/sources.csv` remplies, ou absence d'information signalée dans le rapport.
- [ ] Chaque exemple du rapport montré à côté de l'original, avec la mention « reconstruction ».
- [ ] Consommation énergétique recalculée avec la durée réelle.
- [ ] Biais du jeu décrits à partir de l'aperçu des données et des cas d'échec.
