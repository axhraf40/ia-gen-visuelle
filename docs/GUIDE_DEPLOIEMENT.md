# Guide de déploiement : restauration de zelliges par inpainting

Ce guide explique comment exécuter le projet, publier le dépôt et mettre la démo en ligne. Il suit l'ordre de travail conseillé : entraîner sur Colab (ou Kaggle), récupérer les poids et les résultats, publier le code sur GitHub, puis déployer la démo sur Hugging Face Spaces.

Le notebook n'a pas encore été exécuté sur les vraies images ni sur GPU. Il a été testé de bout en bout sur CPU, en mode rapide, avec les motifs synthétiques. Les durées et la mémoire GPU citées ici sont des estimations à confirmer lors du premier entraînement complet.

Le dépôt du projet est `axhraf40/ia-gen-visuelle` (https://github.com/axhraf40/ia-gen-visuelle). Pour un fork, remplacez `axhraf40` par votre identifiant GitHub ou Hugging Face. Le jeu Kaggle utilisé est `anassiguedmi/moroccan-zellige`.

## Sommaire

1. Exécuter le notebook sur Google Colab
2. Alternative : Kaggle Notebooks
3. Publier le dépôt sur GitHub
4. Déployer la démo sur Hugging Face Spaces
5. Lancer la démo en local
6. Dépannage

## 1. Exécuter le notebook sur Google Colab

### 1.1 Ouvrir le notebook

Deux façons d'ouvrir `notebooks/00_complet_colab.ipynb` :

- depuis GitHub, une fois le dépôt publié : cliquez sur le badge « Open in Colab » du README, ou ouvrez l'adresse suivante après avoir remplacé `axhraf40/ia-gen-visuelle` ;
- depuis votre ordinateur : sur colab.research.google.com, menu Fichier > Importer un notebook, onglet Importer, puis choisissez le fichier `.ipynb`.

```text
https://colab.research.google.com/github/axhraf40/ia-gen-visuelle/blob/main/notebooks/00_complet_colab.ipynb
```

Colab ouvre une copie temporaire. Pour garder vos modifications, faites Fichier > Enregistrer une copie dans Drive, ou Fichier > Enregistrer une copie dans GitHub.

### 1.2 Activer le GPU T4

Menu Exécution > Modifier le type d'exécution, choisissez « GPU T4 », puis Enregistrer. La cellule 0.3 affiche l'appareil utilisé. Vous devez lire une ligne de ce type :

```text
Appareil : cuda
GPU : Tesla T4, 15.8 Go de VRAM
```

Si elle affiche `Appareil : cpu`, le GPU n'est pas actif (voir la section 6.1). Le cours impose un modèle qui tient dans 12 Go de VRAM ; l'estimation actuelle est d'environ 3 Go, à confirmer avec la mémoire maximale affichée par la cellule 6.2.

### 1.3 Choisir le mode d'exécution (cellule 0.2)

Deux interrupteurs se trouvent en haut de la cellule 0.2 :

```python
MODE_RAPIDE = False          # True = test express du pipeline (quelques minutes)
SAUVER_DANS_DRIVE = False    # True = copie results/ et checkpoints/ dans Google Drive
```

`MODE_RAPIDE = True` ramène le jeu à 120 images, entraîne le GAN 2 époques, le VQ-VAE 3 époques et un PixelCNN réduit (4 couches de dimension 64) pendant 2 époques. Ce mode sert à vérifier que tout s'enchaîne sans erreur. Ses chiffres n'ont aucune valeur pour le rapport, et ses poids ne sont pas compatibles avec la démo (voir la section 6.7).

Pour les résultats du rapport, gardez `MODE_RAPIDE = False` : 1 500 images au plus, 60 époques pour chacun des trois réseaux, lots de 32 images, graine 42. Durée estimée sur T4 : 35 à 45 minutes, à confirmer avec `results/tableau_couts.csv`.

Mettez `SAUVER_DANS_DRIVE = True` si vous voulez que la cellule 6.8 copie `results/`, `checkpoints/`, `configs/` et `data/sources.csv` dans `MyDrive/projet_inpainting_zellige`. Colab demandera l'autorisation d'accéder à votre Drive.

### 1.4 Choisir la source des données (cellule 1.1)

```python
SOURCE_DONNEES = "kaggle"     # "kaggle", "zip", "drive" ou "synthetique"
KAGGLE_DATASET = "anassiguedmi/moroccan-zellige"   # déjà rempli
CHEMIN_ZIP = "zelliges.zip"
DOSSIER_DRIVE = "/content/drive/MyDrive/zelliges"
```

#### Option A : kagglehub (conseillée)

1. Sur kaggle.com, ouvrez la page du jeu « Moroccan Zellige ». Son adresse a la forme `https://www.kaggle.com/datasets/<auteur>/<nom-du-jeu>`.
2. Copiez la partie `<auteur>/<nom-du-jeu>` dans `KAGGLE_DATASET`.
3. Si le téléchargement demande une authentification, créez une clé d'API : sur Kaggle, cliquez sur votre avatar > Settings > section API > Create New Token. Le fichier `kaggle.json` téléchargé contient `username` et `key`.
4. Dans Colab, cliquez sur l'icône de clé (Secrets) dans la barre de gauche. Ajoutez deux secrets, `KAGGLE_USERNAME` et `KAGGLE_KEY`, avec les valeurs de `kaggle.json`, et activez l'interrupteur « Accès au notebook » pour chacun.

La cellule 1.3 lit ces secrets avec `google.colab.userdata`, les place dans les variables d'environnement, puis appelle `kagglehub.dataset_download`. Ne collez jamais la clé en clair dans une cellule : elle finirait dans l'historique du notebook et sur GitHub.

#### Option B : archive zip

Mettez `SOURCE_DONNEES = "zip"`. Dans l'onglet Fichiers (icône de dossier à gauche), déposez une archive nommée `zelliges.zip`. Les sous-dossiers sont acceptés : la cellule 1.3 parcourt toute l'arborescence et garde les fichiers `.jpg`, `.jpeg`, `.png`, `.bmp` et `.webp`. Le fichier déposé disparaît à la fin de la session.

#### Option C : Google Drive

Mettez `SOURCE_DONNEES = "drive"` et indiquez dans `DOSSIER_DRIVE` le dossier qui contient les images, par exemple `/content/drive/MyDrive/zelliges`. La cellule 1.3 monte le Drive et vous demande l'autorisation.

#### Option D : motifs synthétiques

Mettez `SOURCE_DONNEES = "synthetique"`. Le code génère des motifs géométriques à symétrie d'ordre 6, 8 ou 12 inspirés des zelliges. Aucun téléchargement n'est nécessaire. Cette option sert à tester le pipeline ou à dépanner quand Kaggle est inaccessible ; les résultats obtenus ne décrivent pas les vrais zelliges et ne doivent pas figurer dans le rapport comme tels.

### 1.5 Lancer l'exécution

Menu Exécution > Tout exécuter. La cellule 1.3 affiche le nombre de fichiers trouvés, puis la cellule 1.4 le découpage obtenu :

```text
train=...  val=...  test=...
```

Vérifiez au passage que le jeu final a bien la forme `(N, 128, 128, 3)` avec N entre 1 000 et 1 500. Les trois entraînements écrivent leurs poids dans `checkpoints/` dès qu'ils se terminent : `gan_generateur.pt`, `vqvae.pt`, puis `pixelcnn.pt`.

### 1.6 Récupérer les résultats et les poids

À la fin, la cellule 6.8 crée deux archives : `resultats_projet.zip` (tout le dossier `results/` : tableaux CSV, figures, exemples) et `poids_modeles.zip` (le dossier `checkpoints/`). Pour les télécharger depuis une cellule :

```python
from google.colab import files
files.download("resultats_projet.zip")
files.download("poids_modeles.zip")
```

Vous pouvez aussi faire un clic droit sur chaque fichier dans l'onglet Fichiers, puis Télécharger. Avec `SAUVER_DANS_DRIVE = True`, tout se trouve déjà dans `MyDrive/projet_inpainting_zellige`.

Fichiers produits par le notebook et utilisés dans le rapport :

| Fichier | Contenu |
|---|---|
| `results/resultats_complets.csv` | une ligne par méthode, forme et taille de masque : PSNR, SSIM, LPIPS, L1 dans le trou, diversité, ms par image |
| `results/tableau_par_methode.csv` | moyennes par méthode |
| `results/tableau_par_ratio.csv` | PSNR et LPIPS selon la taille du trou |
| `results/tableau_par_type_masque.csv` | PSNR selon la forme du masque |
| `results/tableau_couts.csv` | paramètres (millions) et durée d'entraînement (minutes) |
| `results/historique_*.csv` | pertes par époque des trois réseaux |
| `results/figures/*.png` | aperçu des données, masques, reconstruction VQ-VAE, effet de la taille, courbes, 4 propositions, cas d'échec |
| `results/exemples/*.png` | comparaisons visuelles par forme de masque |
| `checkpoints/*.pt` | poids du GAN, du VQ-VAE et du PixelCNN |

### 1.7 Ouvrir la démo depuis Colab

La cellule 7.1 lance Gradio avec `share=True`. Elle affiche une adresse de la forme `https://xxxx.gradio.live`. Ce lien public reste valable 72 heures au plus, et seulement tant que la session Colab tourne : si vous fermez l'onglet ou si Colab coupe la session, le lien meurt. Pour une démo qui reste en ligne pendant la soutenance, déployez-la sur Hugging Face Spaces (section 4).

### 1.8 Variante : les notebooks numérotés 01 à 05

Le dossier `notebooks/` contient aussi le même travail découpé en cinq notebooks : `01_donnees`, `02_baseline_telea`, `03_modeles`, `04_evaluation` et `05_demo`. Ils importent le code de `src/` et s'exécutent dans cet ordre. Leur rôle et les fichiers qu'ils échangent sont décrits dans `notebooks/README.md`.

Dans Colab, chaque notebook ouvert a sa propre machine. Les fichiers écrits par un notebook (`data/jeu_128.npz`, `checkpoints/`, `results/`) ne sont donc visibles par le suivant que si `UTILISER_DRIVE = True` dans la cellule de préparation de chaque notebook : le dépôt est alors cloné dans `MyDrive/inpainting_zelliges`. Cette option est désactivée par défaut. Pour une exécution en une seule session, gardez `00_complet_colab.ipynb`.

## 2. Alternative : Kaggle Notebooks

Kaggle donne un quota hebdomadaire de GPU gratuit, utile quand celui de Colab est épuisé.

### 2.1 Créer le notebook

1. Sur kaggle.com, menu Create > New Notebook.
2. Menu File > Import Notebook, puis choisissez `00_complet_colab.ipynb`.
3. Dans le panneau de droite (Session options), choisissez Accelerator : « GPU T4 x2 » ou « GPU P100 ». Le code n'utilise qu'un seul GPU.
4. Toujours dans ce panneau, activez Internet. Kaggle demande parfois de vérifier votre compte par téléphone pour l'autoriser. Sans Internet, la cellule 0.1 ne peut pas installer `lpips` et `gradio`, et LPIPS ne peut pas télécharger les poids d'AlexNet.

### 2.2 Ajouter le jeu de données

Dans le panneau de droite, cliquez sur « Add Input » (anciennement « Add Data »), cherchez « Moroccan Zellige » et ajoutez le jeu. Ses fichiers apparaissent en lecture seule sous `/kaggle/input/`. Pour connaître le chemin exact, exécutez :

```python
!ls /kaggle/input/
!find /kaggle/input -maxdepth 3 -type d
```

### 2.3 Adapter deux cellules

Dans la cellule 1.1, mettez `SOURCE_DONNEES = "dossier"` et indiquez dans `DOSSIER_LOCAL` le chemin affiché à l'étape précédente :

```python
SOURCE_DONNEES = "dossier"
DOSSIER_LOCAL = "/kaggle/input/<nom-du-jeu>"
```

La colonne `source` de `data/sources.csv` vaudra `dossier` : corrigez-la à la main en indiquant l'identifiant Kaggle.

Gardez `SAUVER_DANS_DRIVE = False` : la cellule 6.8 utilise `google.colab`, absent de Kaggle.

### 2.4 Récupérer les sorties

Le répertoire de travail est `/kaggle/working/`. Les dossiers `results/` et `checkpoints/` s'y trouvent à la fin. Pour les conserver, cliquez sur Save Version > Save & Run All (Commit) : Kaggle réexécute tout le notebook en arrière-plan et garde les fichiers de `/kaggle/working/` dans l'onglet Output de la version. Pendant une session interactive, vous pouvez aussi télécharger un fichier depuis le panneau de droite, section Output.

Le lien `gradio.live` fonctionne sur Kaggle si Internet est activé, avec la même limite de 72 heures.

## 3. Publier le dépôt sur GitHub

### 3.1 Structure exigée par le cours

```text
ia-gen-visuelle/
├── README.md
├── requirements.txt
├── .gitignore
├── notebooks/
│   ├── README.md
│   ├── 00_complet_colab.ipynb
│   ├── 01_donnees.ipynb  02_baseline_telea.ipynb  03_modeles.ipynb
│   └── 04_evaluation.ipynb  05_demo.ipynb
├── src/
│   ├── config.py  data.py  masks.py  models.py
│   ├── train.py   inpaint.py  metrics.py
│   └── jeu.py     checkpoints.py  evaluation.py
├── configs/
│   └── config.yaml
├── data/
│   ├── README.md
│   ├── telecharger_donnees.py
│   └── sources.csv
├── results/
│   ├── *.csv
│   ├── figures/
│   └── exemples/
├── demo/
│   └── app.py
├── report/
│   └── rapport.pdf
└── docs/
    ├── GUIDE_DEPLOIEMENT.md
    ├── LICENCES.md
    ├── FICHE_MODELE.md
    └── ETHIQUE.md
```

Copiez dans `results/` et `configs/` les fichiers récupérés à la section 1.6. Les CSV et les figures pèsent peu et doivent être versionnés : ce sont les preuves des chiffres du rapport.

### 3.2 Ce qui ne doit pas entrer dans Git

Le fichier `.gitignore` du dépôt exclut :

```text
data/brut/
checkpoints/
*.pt
*.zip
__pycache__/
.ipynb_checkpoints/
venv/
.venv/
```

Les images brutes restent hors du dépôt pour deux raisons : leurs licences ne sont pas toutes vérifiées, et le script `data/telecharger_donnees.py` permet de les retrouver. Les poids restent dehors aussi : lors du test en mode rapide, `gan_generateur.pt` pesait déjà environ 67 Mo. GitHub avertit au-delà de 50 Mo et refuse les fichiers de plus de 100 Mo.

Git LFS n'est pas conseillé ici. Le quota gratuit de GitHub pour LFS est faible, chaque clone consomme de la bande passante, et les évaluateurs qui clonent sans LFS récupèrent des fichiers pointeurs inutilisables. Publiez plutôt les poids sur Hugging Face (section 4.4) ou en pièce jointe d'une Release GitHub, et indiquez le lien dans le README.

### 3.3 Créer le dépôt et faire le premier envoi

Créez un dépôt vide sur github.com (bouton New, sans README ni `.gitignore` puisque vous les avez déjà). Puis, depuis le dossier du projet :

```bash
cd <depot>
git init
git branch -M main
git add .
git status            # vérifier qu'aucun .pt, .zip ni data/brut/ n'apparaît
git commit -m "Structure du projet, notebook et documentation"
git remote add origin https://github.com/axhraf40/ia-gen-visuelle.git
git push -u origin main
```

Si un fichier lourd a été ajouté par erreur avant le commit :

```bash
git rm --cached checkpoints/gan_generateur.pt
git commit -m "Retire les poids du suivi Git"
```

### 3.4 Travailler au fil du projet

Faites des commits petits et réguliers, avec un message qui dit ce qui change. Le cours évalue aussi l'historique du dépôt.

```bash
git add src/models.py
git commit -m "PixelCNN : 12 couches, dimension 128"
git push
```

Exemples de messages utiles : « Ajoute les masques irréguliers », « Corrige le calcul de la L1 dans le trou », « Résultats de l'entraînement complet sur T4 ». Évitez « mise à jour » ou « fix ».

Utilisez les issues GitHub (onglet Issues) pour noter les tâches et les problèmes : une issue par tâche (« Remplir les licences dans data/sources.csv », « Mesurer le temps d'inférence du PixelCNN sur CPU »). Fermez-les depuis un commit en écrivant `Closes #3` dans le message. Si vous travaillez en binôme, assignez chaque issue à une personne.

## 4. Déployer la démo sur Hugging Face Spaces

Un Space héberge gratuitement la démo Gradio sur un processeur (offre « CPU basic »), avec une adresse fixe du type `https://huggingface.co/spaces/axhraf40/<space>`. Un Space gratuit se met en veille après une période sans visite et redémarre à la visite suivante, ce qui prend quelques minutes : ouvrez-le avant la soutenance.

### 4.1 Créer le Space

1. Créez un compte sur huggingface.co.
2. Cliquez sur votre avatar > New Space.
3. Donnez un nom (par exemple `restauration-zelliges`), choisissez le SDK Gradio, le matériel « CPU basic » (gratuit) et la visibilité Public.
4. Créez un jeton d'accès en écriture : avatar > Settings > Access Tokens > Create new token, type Write.

### 4.2 Préparer le dossier à envoyer

Le Space a besoin de son propre dossier, avec un `app.py` à la racine :

```text
space/
├── README.md            # en-tête YAML lu par Hugging Face
├── app.py               # point d'entrée, importe demo/app.py
├── requirements.txt
├── demo/
│   └── app.py
├── src/
│   ├── config.py  data.py  masks.py  models.py
│   └── train.py   inpaint.py  metrics.py
├── checkpoints/
│   ├── gan_generateur.pt
│   ├── vqvae.pt
│   └── pixelcnn.pt
└── results/exemples/    # facultatif : demo_0.png, demo_1.png, demo_2.png
```

Contenu de `space/app.py` :

```python
# Point d'entrée Hugging Face Spaces : réutilise la démo du dépôt.
from demo.app import demo

demo.launch()
```

`demo/app.py` ajoute la racine du dépôt au chemin Python et se place dans ce dossier avant de charger `src/` et `checkpoints/`. L'importer depuis la racine du Space fonctionne donc sans modification. Le bloc `if __name__ == "__main__"` de `demo/app.py` ne s'exécute pas lors de l'import, ce qui évite un double lancement.

Contenu de `space/README.md`. L'en-tête est obligatoire. Mettez dans `sdk_version` la version de Gradio avec laquelle vous avez testé la démo en local, affichée par `python -c "import gradio; print(gradio.__version__)"` :

```yaml
---
title: Restauration de zelliges
colorFrom: blue
colorTo: green
sdk: gradio
sdk_version: "<version de gradio installée en local>"
app_file: app.py
pinned: false
---

Démo du projet d'inpainting de zelliges (EMSI, module IA générative visuelle).
Code : https://github.com/axhraf40/ia-gen-visuelle
```

Pour `requirements.txt`, reprenez celui du dépôt. Pour éviter de télécharger PyTorch avec CUDA, inutile sur un processeur, ajoutez en première ligne :

```text
--extra-index-url https://download.pytorch.org/whl/cpu
```

Vous pouvez retirer `kagglehub` du fichier du Space : la démo ne télécharge pas de données. Ne retirez `gradio` que si `sdk_version` est renseigné, car Hugging Face installe alors cette version lui-même.

Les trois fichiers de poids doivent provenir d'un entraînement avec `MODE_RAPIDE = False`. La démo construit le PixelCNN avec les dimensions de `src/config.py` (12 couches, dimension 128) ; des poids du mode rapide provoquent une erreur au chargement.

### 4.3 Envoyer les fichiers

Méthode 1, par le navigateur : sur la page du Space, onglet Files > Add file > Upload files. Glissez les dossiers et fichiers, puis Commit. Les fichiers lourds comme les `.pt` sont gérés automatiquement.

Méthode 2, avec `huggingface_hub` (plus sûre pour plusieurs dossiers) :

```bash
pip install -U huggingface_hub
hf auth login          # collez le jeton Write
```

Avec une version ancienne de `huggingface_hub`, la commande de connexion est `huggingface-cli login`.

```python
from huggingface_hub import HfApi

api = HfApi()
api.create_repo("axhraf40/restauration-zelliges", repo_type="space",
                space_sdk="gradio", exist_ok=True)
api.upload_folder(folder_path="space", repo_id="axhraf40/restauration-zelliges",
                  repo_type="space", commit_message="Démo Gradio et poids entraînés")
```

Le Space se construit tout seul après chaque envoi. Suivez la construction dans l'onglet Logs (bouton à côté du statut « Building »). Quand le statut passe à « Running », la démo est en ligne.

### 4.4 Option : poids dans un dépôt de modèle séparé

Si vous préférez séparer code et poids, envoyez les `.pt` dans un dépôt de modèle :

```python
from huggingface_hub import HfApi

api = HfApi()
api.create_repo("axhraf40/inpainting-zelliges-poids", repo_type="model",
                exist_ok=True)
api.upload_folder(folder_path="checkpoints", path_in_repo="checkpoints",
                  repo_id="axhraf40/inpainting-zelliges-poids", repo_type="model")
```

Puis, dans `space/app.py`, téléchargez-les avant d'importer la démo :

```python
import os
from huggingface_hub import hf_hub_download

os.makedirs("checkpoints", exist_ok=True)
for nom in ["gan_generateur.pt", "vqvae.pt", "pixelcnn.pt"]:
    hf_hub_download("axhraf40/inpainting-zelliges-poids", f"checkpoints/{nom}",
                    local_dir=".")

from demo.app import demo
demo.launch()
```

Ce dépôt de modèle sert aussi de lien de téléchargement des poids pour le README GitHub. Ajoutez-y la fiche `docs/FICHE_MODELE.md` comme `README.md`.

### 4.5 Temps de réponse sur processeur

Telea répond presque immédiatement et le GAN fait un seul passage du réseau par proposition. Le PixelCNN est beaucoup plus lent : il prédit les codes manquants un par un, avec un passage complet du réseau par case de la grille 32 × 32 touchée par le masque, et recommence pour chacune des 4 propositions. Sur le processeur gratuit d'un Space, une grande zone peinte peut demander une attente longue. Mesurez ce temps avant la soutenance et notez-le dans le rapport. Repère : 303 ms par image sur le GPU T4 de Colab, donc nettement plus sur un processeur. Pour la présentation en direct, peignez une zone modeste, ou montrez le GAN puis lancez le PixelCNN pendant que vous commentez.

## 5. Lancer la démo en local

Il faut Python 3.10 ou plus récent, et les trois fichiers de poids dans `checkpoints/` à la racine du dépôt.

Sous Linux ou macOS :

```bash
git clone https://github.com/axhraf40/ia-gen-visuelle.git
cd <depot>
python3 -m venv venv
source venv/bin/activate
pip install --upgrade pip
pip install -r requirements.txt
mkdir -p checkpoints        # puis copier les trois fichiers .pt dedans
python demo/app.py
```

Sous Windows (PowerShell) :

```powershell
git clone https://github.com/axhraf40/ia-gen-visuelle.git
cd <depot>
python -m venv venv
venv\Scripts\Activate.ps1
pip install --upgrade pip
pip install -r requirements.txt
mkdir checkpoints           # puis copier les trois fichiers .pt dedans
python demo\app.py
```

Ouvrez ensuite http://127.0.0.1:7860 dans le navigateur. Arrêtez le serveur avec Ctrl+C.

Si PowerShell refuse d'exécuter `Activate.ps1`, lancez d'abord :

```powershell
Set-ExecutionPolicy -Scope CurrentUser RemoteSigned
```

Pour utiliser la démo :

1. Chargez une image de zellige (ou cliquez sur un exemple s'il y en a dans `results/exemples/`).
2. Avec l'outil pinceau, peignez la zone à restaurer.
3. Choisissez la méthode : VQ-VAE + PixelCNN, GAN U-Net ou Telea.
4. Cliquez sur Restaurer. L'encadré « Entrée vue par le modèle » montre l'image ramenée en 128 × 128 avec le trou en blanc, et la galerie affiche les propositions (4 pour le GAN et le PixelCNN, 1 pour Telea, qui est déterministe).

## 6. Dépannage

### 6.1 Pas de GPU

Symptôme : la cellule 0.3 affiche `Appareil : cpu` et le message « Pas de GPU ».

- Vérifiez Exécution > Modifier le type d'exécution > GPU T4, puis relancez toutes les cellules depuis le début.
- Si Colab répond qu'aucun GPU n'est disponible, le quota gratuit est épuisé pour le moment. Réessayez plus tard ou passez sur Kaggle (section 2).
- Sur CPU, n'exécutez que `MODE_RAPIDE = True`. L'entraînement complet y serait beaucoup trop long.

### 6.2 Mémoire insuffisante

Symptôme : `torch.OutOfMemoryError: CUDA out of memory` (ou `RuntimeError: CUDA out of memory` selon la version de PyTorch).

- Redémarrez la session (Exécution > Redémarrer la session) pour libérer la mémoire occupée par une exécution précédente.
- Réduisez la taille des lots dans la cellule 0.2, puis relancez tout :

```python
CFG["batch"] = 16
```

- Les fonctions `inpaint_gan` et `inpaint_vq` traitent les images de test par lots de 64. Si l'erreur survient pendant l'évaluation, ajoutez `batch=16` aux appels de ces fonctions dans la cellule 6.1.
- Si c'est la mémoire vive (RAM) qui sature et que la session plante, baissez `CFG["max_images"]`, par exemple à 1 000, le bas de la fourchette conseillée par le sujet.

### 6.3 Kaggle répond 403 ou 401

Symptôme : `403 Client Error: Forbidden` ou `401 Unauthorized` dans la cellule 1.3.

- Vérifiez que les secrets s'appellent exactement `KAGGLE_USERNAME` et `KAGGLE_KEY`, et que l'interrupteur « Accès au notebook » est activé pour les deux.
- Une clé régénérée sur Kaggle invalide l'ancienne : recopiez la nouvelle.
- Ouvrez la page du jeu dans le navigateur, connecté à votre compte : certains jeux demandent d'accepter des conditions avant le téléchargement.
- Vérifiez `KAGGLE_DATASET` : il faut `<auteur>/<nom-du-jeu>`, sans `https://www.kaggle.com/datasets/` devant.
- En dernier recours, téléchargez l'archive depuis la page Kaggle (bouton Download) et utilisez l'option zip.

### 6.4 LPIPS indisponible sans réseau

Symptôme : la cellule `src/metrics.py` affiche `LPIPS indisponible : ...`, et les colonnes `LPIPS` et `diversite` de `results/resultats_complets.csv` contiennent `NaN`.

Au premier appel, la bibliothèque `lpips` télécharge les poids d'AlexNet depuis les serveurs de PyTorch. Sans accès Internet, ce téléchargement échoue et le notebook continue sans LPIPS. Activez Internet (indispensable sur Kaggle), puis réexécutez la cellule `src/metrics.py` et la partie 6. Sur une machine hors ligne, copiez à la main le fichier de poids d'AlexNet de torchvision dans le cache de PyTorch :

```bash
mkdir -p ~/.cache/torch/hub/checkpoints
# copier ici alexnet-owt-7be5be79.pth, téléchargé depuis une machine connectée
```

Un rapport sans LPIPS perd la mesure de diversité entre les 4 propositions, qui est au cœur du sujet. Ne rendez pas de résultats avec ces colonnes vides.

### 6.5 Gradio : « Peignez la zone à restaurer avec le pinceau »

Ce message apparaît quand la démo ne trouve aucun pixel peint.

- Chargez l'image d'abord, puis sélectionnez l'outil pinceau dans la barre de l'éditeur avant de peindre. La gomme et le recadrage ne créent pas de masque.
- Peignez sur l'image elle-même : la démo lit le calque de dessin (canal alpha) et, à défaut, compare l'image composée à l'image de fond.
- Après la réduction en 128 × 128, un trait très fin peut disparaître. Agrandissez le pinceau avec le réglage de taille.
- Avec une version de Gradio antérieure à 4, `gr.ImageEditor` n'existe pas. Vérifiez la version :

```bash
python -c "import gradio; print(gradio.__version__)"
pip install -U "gradio>=4.44"
```

Le message « Chargez d'abord une image » signifie que l'éditeur est vide.

### 6.6 Session Colab coupée

Colab coupe les sessions gratuites après une période d'inactivité ou au-delà d'une durée maximale. Tout ce qui n'a pas été copié est perdu, poids compris.

- Gardez l'onglet ouvert et au premier plan pendant l'entraînement.
- Mettez `SAUVER_DANS_DRIVE = True` avant de lancer.
- Pour ne pas tout perdre si la coupure arrive avant la cellule 6.8, ajoutez après chaque entraînement (cellules 4.x, 5.x) une copie des poids dans Drive :

```python
from google.colab import drive
drive.mount("/content/drive")
!mkdir -p /content/drive/MyDrive/projet_inpainting_zellige
!cp -r checkpoints results /content/drive/MyDrive/projet_inpainting_zellige/
```

Le notebook ne sait pas reprendre un entraînement interrompu. Après une coupure, relancez tout, ou rechargez les poids déjà sauvegardés avec `load_state_dict` à la place des cellules d'entraînement correspondantes.

### 6.7 Erreur au chargement des poids dans la démo

Symptôme : `FileNotFoundError: checkpoints/gan_generateur.pt`, ou `Error(s) in loading state_dict for PixelCNNConditionnel` avec des tailles qui ne correspondent pas.

- `FileNotFoundError` : les trois fichiers `.pt` doivent se trouver dans `checkpoints/` à la racine du dépôt (ou du Space), avec ces noms exacts.
- Erreur de tailles : les poids viennent d'un entraînement avec `MODE_RAPIDE = True`, qui utilise un PixelCNN de 4 couches et de dimension 64. Réentraînez avec `MODE_RAPIDE = False`. Vérifiez aussi que `src/config.py` contient `MODE_RAPIDE = False`.
- Sur une machine sans GPU, les poids sont chargés avec `map_location=DEVICE`, donc des poids entraînés sur GPU fonctionnent sur CPU sans conversion.
