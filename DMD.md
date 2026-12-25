# DMD s5 · Ouverture des yeux

Le [kit de soutenance](DEMO_JURY.md) décrit les fichiers à fournir, l'inférence CPU et la reproduction sur GPU.

Exécuter les commandes PowerShell depuis la racine du projet, avec Python 3.11.
Les sorties DMD sont séparées du système historique d'alertes. Aucun script DMD
ne réécrit les vidéos ou les annotations sources.

## Installation locale

Le poste configuré dispose déjà de `.venv`. Dans une installation neuve, créer
l'environnement puis installer les bibliothèques ci-dessous. Le modèle MediaPipe
déjà fourni est requis pour les modes `eyes` et `face`.

```powershell
python -m venv .venv
$py = ".\.venv\Scripts\python.exe"
& $py -m pip install -r requirements-dmd.txt
& $py -m pip install torch==2.9.1 --index-url https://download.pytorch.org/whl/cpu
```

Pour reprendre dans un nouveau terminal avec cet environnement, seule cette ligne est nécessaire.

```powershell
$py = ".\.venv\Scripts\python.exe"
```

## 1. Inventaire

```powershell
& $py -m src.data.audit_dmd
```

`reports/dmd_audit.{md,json}` détaille les résultats par session. Par défaut le lecteur
parcourt la totalité des vidéos et compare le nombre de trames au conteneur.
`--quick` limite ce contrôle à trois positions. Ce contrôle structurel ne vérifie
pas visuellement la qualité de chaque image. En cas d'erreur bloquante, arrêter
la séquence et consulter le rapport.

Les 7 sujets ont 8 sessions, dont 2 pour le sujet 10. Chaque session fournit face,
body et mosaic. La vue hands déclarée manque et la mosaïque est associée par son
nom. Les ID 4, 5 et 6 changent de signification. La vue face du sujet 1 finit une
image avant la chronologie JSON. Quatre vues body finissent 1 ou 2 images avant
la fin après décalage. Le modèle utilise uniquement la vue face.

## 2. Normalisation

```powershell
& $py -m src.data.parse_annotations
```

Le fichier généré `configs/labels.yaml` associe chaque couple (session, action_id)
au type OpenLABEL exact. Les types manquants sont signalés par `UNKNOWN_ID`.
`data/interim/intervals.csv` contient toutes les actions, y compris les
chevauchements entre un bâillement, un clignement et un état oculaire.
Les bornes en images sont inclusives. La fin en secondes est exclusive.

## 3. Extraction et splits

```powershell
& $py -m src.data.build_dataset
```

`configs/pipeline.yaml` fixe l'échantillonnage, le recadrage, les sujets et la
graine. Un générateur parcourt la vidéo séquentiellement et retient les indices
arrondis de k × FPS natifs / FPS cible. Image annotée = image locale + frame_shift,
nul sur les huit vues frontales. Le mode `eyes` aligne les coins externes des yeux
par rotation et normalise le rectangle en niveaux de gris. Les modes `face` et
`none` utilisent respectivement le visage entier et l'image entière.
Les échecs de détection sont comptés dans `reports/dmd_dataset.json`.

Seuls les états stables `eyes_state/open` et `eyes_state/close` alimentent le CNN.
La classe positive est la seconde. Les transitions et les états indéfinis sont
exclus des cibles binaires. Le sous-échantillonnage à 3 Hz peut manquer des
clignements. Ce protocole évalue un état par image, sans diagnostic de somnolence.

| Split | Sujets | Avec lunettes |
|---|---|---|
| train | 5, 6, 10, 13 | aucun |
| val | 7 | aucun |
| test | 1, 9 | 1 |

Le sujet 1 est le seul porteur de lunettes déclaré. Le test évalue ce cas inédit
sans réutiliser le conducteur en apprentissage. L'effet des lunettes ne peut être
isolé de l'identité. Conserver le test hors du choix des hyperparamètres.
Relancer l'extraction puis l'entraînement après toute modification des cibles,
des splits ou du prétraitement. Seules les images de `samples.csv` sont lues.

## 4. Apprentissage

```powershell
& $py -m src.models.train --smoke --device cuda
```

Le test rapide sélectionne au plus 96 images par sujet de train et de validation
pendant deux époques. Le CNN comprend trois blocs convolution, normalisation,
ReLU et pooling. AdamW optimise une entropie croisée pondérée par les effectifs
du train. Le meilleur F1 macro de validation détermine le checkpoint.
Les historiques et paramètres sont sauvegardés dans `reports/dmd_smoke_cuda/`.
Si MLflow est installé, le suivi est local dans `reports/dmd_mlflow.db`.

L’entraînement et l’évaluation complète exigent CUDA. Omettre `--smoke` pour
le modèle complet. Les nouvelles sorties portent le suffixe `_cuda`.

### Colab GPU

Copier dans un environnement Colab autorisé uniquement `src/`, `scripts/`,
`configs/` et `data/processed/` en conservant les sous-dossiers. Les recadrages
restent des données personnelles. Aucun transfert n'est effectué par les scripts.
Sélectionner un runtime GPU puis exécuter à la racine du projet dans Colab.
PyTorch CUDA et OpenCV sont fournis par le runtime. MediaPipe ne sert qu'à
l'extraction et à l'inférence sur images brutes.

```python
%pip install -q pyyaml scikit-learn matplotlib
!python scripts/colab_dmd.py
```

Le script enchaîne entraînement et évaluation. Récupérer `reports/dmd_cuda_*.zip`
avant de fermer le runtime (poids, métriques, code, index et empreintes SHA-256).

## 5. Évaluation, inférence et tests

### P2 · Validation par conducteur sur Colab

1. À la racine du projet en runtime GPU, fournir `src/`, `configs/`, `data/processed/`, `data/interim/intervals.csv` et `reports/dmd_audit.json`.
2. `%pip install -q pyyaml scikit-learn matplotlib`
3. `!python -m src.models.cv` entraîne les sept plis CUDA, calibre sur validation et archive le rapport.
4. `!python -m src.models.cv --verify "$(ls -t reports/dmd_cv/*.zip | head -1)"` vérifie toutes les empreintes avant téléchargement.

```powershell
& $py -m src.eval.episodes
& $py -m unittest discover -s tests -v
& $py -c "from pathlib import Path; from src.api.predict import predict_video_or_frames; v=next(Path('data/raw/dmd_extract/1/s5').glob('*_face.mp4')); print(next(predict_video_or_frames(v, Path('models/dmd/smoke.pt'))))"
```

Le rejeu historique utilise les décisions binaires archivées et génère
`reports/dmd_episodes/summary.md` et `summary.json`. Pour le modèle complet GPU,
exécuter `& $py -m src.eval.evaluate --device cuda`. Pour la baseline historique, utiliser
`predict_video_or_frames(v)`. Le générateur accepte aussi un itérable d'images
BGR uint8 déjà cadencées avec un argument `fps` facultatif. Chaque dictionnaire
est sérialisable en JSON. L'absence de visage produit `TRACKING_LOST` et des
probabilités nulles. Pour FastAPI, réutiliser ce générateur dans un endpoint
synchrone et un flux JSON par ligne. Aucun serveur n'est démarré.

Le test utilise toutes les images retenues des deux sujets réservés. Chaque
dossier de rapport contient `run.json`, `history.json`, `test.json`,
`errors.csv`, `errors.md`, `learning.png` et `test.png`. La matrice est lue
en lignes réelles et colonnes prédites. Un groupe absent est enregistré
sous forme de valeur JSON nulle. Les courbes ROC et précision-rappel portent
sur la fermeture. Le trait gris de la courbe précision-rappel indique la
fréquence de cette classe.

## Arborescence DMD

```text
configs/{pipeline,labels}.yaml
data/
  raw/dmd_extract/<subject_id>/s5/            sources inchangées
  interim/intervals.csv
  processed/
    splits.json
    samples.csv
    frames/<subject_id>/s5/<session>/*.png
src/
  dmd.py
  vision_dmd.py
  data/{audit_dmd,parse_annotations,build_dataset}.py
  models/{dataset,baseline,train}.py
  eval/{metrics,evaluate}.py
  api/predict.py
scripts/colab_dmd.py
models/dmd/{smoke,baseline}.pt
reports/
  dmd_audit.{json,md}
  dmd_dataset.json
  dmd_{smoke,baseline}/
tests/test_dmd.py
requirements-dmd.txt
```
