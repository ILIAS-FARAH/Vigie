# Démo jury DMD

## Fichiers à fournir avec le dépôt Git

1. `reports/dmd_cv/20261225T124004432296Z.zip` contient le checkpoint du pli 1 et les résultats des sept plis. Son SHA-256 est `4c42f119743a6d71b1a18a2cf1ae21b0778cc6c58ad20de678a487f1b772d3a8`.
2. `models/face_landmarker.task` sert au recadrage des yeux par MediaPipe.
3. L’extrait vidéo de démonstration, par exemple les quatre AVI de `data/videos_brutes/`. Pour un nouveau rejeu de la validation croisée, fournir également les recadrages DMD de `data/processed/frames/` référencés dans `samples.csv`.

Le [CSV des quatre AVI](data/demo_jury/annotations.csv) reste en `todo` jusqu’à la saisie des annotations humaines. Le rappel et le taux de fausses alertes restent indéterminés pour ces vidéos. [Résultats archivés](reports/dmd_cv/pfa_cloture.md)

## Windows 11 · inférence CPU sur un poste de 8 Go

Depuis la racine du projet, avec Python 3.11. Sur une installation neuve, préparer l’environnement CPU.

```powershell
python -m venv .venv
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install -r requirements-dmd.txt
& $py -m pip install 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cpu
```

Dans une session PowerShell sans surcharge CUDA, vérifier l’archive puis lancer l’inférence à 3 FPS avec le seuil par défaut de 0,50. Cette commande affiche les changements d’état et de niveau.

```powershell
$py = '.\.venv\Scripts\python.exe'
Get-FileHash -Algorithm SHA256 -LiteralPath reports/dmd_cv/20261225T124004432296Z.zip
@'
from src.api.predict import predict_video_or_frames

previous = None
for row in predict_video_or_frames("data/videos_brutes/Sujet1_Homme_SansLunettes.avi", device="cpu"):
    state = (row["status"], row["level"])
    if state != previous:
        print(row["time_s"], *state)
        previous = state
'@ | & $py -B -
```

Le chargement valide l’archive en lecture seule. Les empreintes du ZIP sont mises en cache par processus pour une même version du fichier. L’export est explicite et nécessite un dossier accessible en écriture.

```powershell
& $py -B -m src.eval.artifacts --write-reports
```

## Entraînement et validation GPU · RTX A3000

Commandes de reproduction depuis un espace de travail dédié, avec les recadrages DMD déjà préparés. La soutenance utilise le checkpoint fourni dans le ZIP.

```powershell
$py = '.\.venv\Scripts\python.exe'
& $py -m pip install --target .venv/cuda --no-deps 'torch==2.9.1' --index-url https://download.pytorch.org/whl/cu128
$env:PYTHONPATH = (Resolve-Path -LiteralPath .venv/cuda).Path
& $py -B -c "import torch; assert torch.cuda.is_available(); print(torch.cuda.get_device_name(0))"
& $py -B -m src.models.cv
```

Le module CV entraîne et valide les sept plis sur CUDA. Pour vérifier le ZIP de référence seul, utiliser `& $py -B -m src.models.cv --verify reports/dmd_cv/20261225T124004432296Z.zip`.
