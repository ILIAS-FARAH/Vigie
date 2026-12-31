# PFA — Détection de la somnolence du conducteur en temps réel
### Système d'alerte progressif à 3 niveaux — CPU uniquement

Le [guide DMD s5](DMD.md) décrit la branche expérimentale PyTorch pour classer les yeux ouverts ou fermés, ses commandes PowerShell, ses splits par conducteur et son exécution GPU sur Colab. Cette branche est indépendante des alertes temporelles ci-dessous.

Ce projet implémente un système non intrusif de détection de la fatigue au volant à partir d'une simple caméra (webcam ou fichier vidéo). Il s'appuie sur **MediaPipe Face Landmarker** (478 points 3D), sur l'**EAR** (Eye Aspect Ratio), le **MAR** (Mouth Aspect Ratio) et l'**estimation de pose de tête** par `cv2.solvePnP`. Une calibration automatique de 3 secondes adapte les seuils à chaque conducteur, puis une machine à états progressive déclenche des alertes visuelles et sonores de niveau 1 à 3.

Le projet est conçu pour fonctionner **sans GPU**, sur un ordinateur portable standard, et produit les livrables expérimentaux de la **Task 2** (vidéos annotées, courbes EAR, rapports et tableau comparatif).

---

## Démonstration et résultats

Double-cliquer sur [lancer_dashboard.bat](lancer_dashboard.bat) pour ouvrir **Vigie** sur [127.0.0.1:8765](http://127.0.0.1:8765/). Le serveur utilise le Python de `.venv` lorsqu'il existe. Fermer la console ou taper Ctrl+C pour l'arrêter.

- **Direct** · Démarrer la webcam, garder la tête droite et les yeux naturellement ouverts pendant la calibration. Le son s'active à la demande. L'onglet utilise les règles webcam, avec un seuil de 60 % de l'EAR de référence et un premier avertissement oculaire à 800 ms. **Arrêter** ouvre la relecture de la capture locale. Une recalibration conserve le temps écoulé depuis le début.
- **Relecture** · Choisir une séquence puis cliquer sur une alerte ou sur la frise. **Revoir un N2** positionne le lecteur sur un cas de niveau 2. Le bouton d'annotations commute entre la vidéo source et la copie annotée. Les mesures et les événements proviennent du profil vidéo initial.
- **Évaluation → Vidéos annotées** · Comparer les rappels et les fausses alertes en nombre ou par heure. Cliquer sur le nom d’une vidéo pour la revoir. Les autres vues conservent la comparaison des profils, les seuils DMD et les prédictions hors sujet du Random Forest.

Valider au moins une catégorie en relecture pour activer **Rapport PDF de soutenance**. Le rapport regroupe les vidéos historiques validées dans le navigateur et les imports et captures disponibles dans cet onglet. Chaque geste est évalué sur les seules vidéos validées pour ce geste. Le rappel utilise le total des détections rapporté au total attendu, et les fausses alertes par heure utilisent le cumul des durées correspondantes. Les profils initial et webcam sont identifiés dans le détail. Les importations répétées d’un même fichier comptent comme des sessions distinctes.

Le serveur local produit le PDF en mémoire à partir des noms, durées, profils et décomptes. En mode fichier hors ligne, choisir « Enregistrer au format PDF » dans la fenêtre d’impression.

### Retrouver une session après redémarrage

1. Après l’import ou l’arrêt de la webcam, cliquer sur **Sauvegarder** au-dessus du lecteur. Attendre la confirmation « Dans la bibliothèque » avant de fermer le serveur.
2. Les annotations ajoutées, modifiées, supprimées ou validées ensuite sont enregistrées automatiquement pour cette session. Terminer la saisie d’un intervalle avant de fermer. En cas de conflit entre deux onglets, exporter les changements en CSV avant de recharger la version sur disque.
3. Relancer `lancer_dashboard.bat` et ouvrir **Relecture → Bibliothèque**. Le lecteur retrouve la vidéo et les mesures sans nouvelle analyse. Les gestes validés alimentent les graphes et le PDF même avant de rouvrir la vidéo.

Chaque dossier `data/vigie/<identifiant>/` contient le MP4 muet analysé, les mesures horodatées et le bilan automatique dans `session.json`, les annotations et leur statut dans `library.json`. Les métriques par geste sont recalculées à partir de ces données. Ce stockage local exclu de Git contient des images de visage. Pour déplacer la bibliothèque, copier le dossier complet après avoir fermé le serveur. Les sessions sans sauvegarde restent temporaires.

Dans **Relecture**, utiliser **Importer une vidéo** pour analyser un MP4, MOV, AVI, MKV ou WebM local avec les règles webcam. Prévoir au départ au moins trois secondes de visage visible, yeux ouverts. Le lecteur des sessions et imports se met en pause à l’instant cliqué dans le journal. Le bouton œil active le zoom quand les yeux sont localisés, y compris sur les quatre séquences historiques. La première reconstruction avec `python demo.py` calcule leurs cadres par image dans `evaluation/videos/*.eyes.json`.

**Relecture → Annoter** fonctionne pour les imports, captures et vidéos historiques.

1. Choisir **Yeux**, **Bâillement** ou **Hochement** et parcourir la vidéo, idéalement avant de consulter les alertes. Marquer chaque fermeture jusqu’à la réouverture, chaque bâillement jusqu’à la fermeture de la bouche et chaque hochement de la descente au retour de la tête. Ajuster les bornes avec ±1 image et ajouter l’intervalle. Deux gestes différents peuvent se chevaucher.
2. Cliquer sur un intervalle pour le revoir ou sur le crayon pour le corriger. Valider chaque catégorie après revue intégrale, même en l’absence de geste. Une correction annule uniquement la validation de la catégorie modifiée. Cliquer sur une ligne du tableau via le nom du geste pour retrouver ses fausses alertes horodatées.
3. Exporter le **CSV** du geste sélectionné et les **Résultats JSON** des trois catégories séparément du ZIP automatique. Les annotations des séquences historiques restent dans le navigateur. Seul le CSV des yeux est destiné à `scripts/eval_demo_jury.py`. Aucun export ne remplace automatiquement le fichier de référence.

Le tableau mesure les **alertes par motif**. Chaque nouvelle apparition d’un geste dans le motif N1–N3 compte une fois, y compris dans une alerte combinée. La mémoire du moteur peut regrouper plusieurs gestes rapprochés sous un même motif continu. Un intervalle humain explique au plus un début d’alerte du même type dans [début, fin[. Les autres débuts de ce type sont des fausses alertes, avec extrapolation horaire sur toute la vidéo. Le rappel porte sur les fermetures ≥ 1 s, tous les bâillements et tous les hochements. Une fermeture brève peut expliquer une alerte sans entrer dans le rappel. Le rappel est indéfini sans geste attendu. Ces scores sont distincts des résultats DMD.

Le **ZIP** regroupe la vidéo, les mesures et alertes CSV, les graphiques PNG, les gestes automatiques et le bilan JSON. Le mode fichier hors ligne prend en charge les séquences historiques. Pour la bibliothèque, la capture et l’import, lancer le serveur avec les dépendances de `requirements.txt`.

La [page hors ligne](evaluation/index.html) et son dossier `evaluation/videos` permettent aussi de présenter la relecture et les graphes sans démarrer le serveur. Pour reconstruire la page après modification des données ou des sources HTML, CSS et JS, exécuter `python demo.py` avec les sorties de l'évaluation, les mesures de `data/mesures` et les vidéos locales disponibles. Le comparatif DMD utilise le tableau de `reports/dmd_cv/pfa_cloture.md`.

- [Rapport de huit pages](output/pdf/Evaluation_somnolence.pdf) avec les mesures des deux personnes, les exemples de clignement et de fermeture, les essais de robustesse, la validation et le choix de MediaPipe.
- [Synthèse par vidéo](evaluation/synthese.csv), [épisodes horodatés](evaluation/episodes.csv), [chronologie](evaluation/chronologie.csv), [sensibilité](evaluation/sensibilite.csv) et [robustesse](evaluation/robustesse.csv).
- [Validation par sujet](evaluation/validation.csv), [métriques détaillées](evaluation/metriques.json) et [prédictions hors entraînement](resultats_task2/predictions_hors_sujet.csv). Les neuf graphiques PNG sont dans `evaluation/`.

### Résultats du lot fourni

Les quatre fichiers locaux attribués à YawDD dans le projet totalisent **10 564 images** en **352,13 s**. Après calibration, le système repère 144 clignements normaux, 11 clignements lents, 6 fermetures prolongées, 13 bâillements et 8 hochements possibles. Ces décomptes dépendent des seuils et ne constituent pas des annotations humaines. Les fichiers avec et sans lunettes ont des durées et des comportements différents. Les résultats décrivent ces prises uniquement.

Le taux de suivi sur les vidéos d’origine est de 10 563 images retenues sur 10 564. Pour éprouver le filtre, `collecte.py` prélève une image par seconde lorsque les repères de la séquence complète permettent de positionner un masque. Trois détecteurs distincts traitent ces images plus espacées. Sur 353 instants, 342 images originales et 340 images assombries restent exploitables. Parmi les 340 paires sombres mesurables, 10 changent de côté du seuil. Le masque uniforme laisse 339 visages localisés mais aucune mesure acceptée. Ce test ne couvre ni les reflets ni les occultations texturées.

### Comparaison des deux modèles

Le nouvel entraînement conserve la forêt aléatoire, les deux plis par sujet, les quatre vidéos et les 10 023 fenêtres de test. Le premier modèle utilisait les 27 variables de `data/dataset_features.csv`. Le nouveau modèle utilise les maxima sur six secondes de quatre mesures causales, à savoir la durée de fermeture des yeux, la durée d’ouverture de bouche, la durée de baisse de tête et l’amplitude de la baisse de tête. Tous les signaux proviennent d’images courantes ou antérieures. Les niveaux du moteur de règles ne sont jamais fournis au classifieur en entrée.

Dans `src/scenarios.py`, 120 séquences de signaux simulés avec bruit et plusieurs cadences produisent 16 120 fenêtres d’entraînement dont 3 253 de niveau 2. Chaque pli utilise les mêmes simulations et uniquement les données réelles de la personne d’entraînement. Les fenêtres simulées ne figurent jamais dans les métriques. Le modèle livré est réentraîné sur l’ensemble du lot et des simulations. L’augmentation se désactive si les cibles viennent d’annotations externes ou si les quatre niveaux ne sont pas présents. L’entraînement utilise alors les 27 variables et le filtre initial.

| Sortie brute sur vidéos réelles | Avant | Après |
|---|---:|---:|
| Accord avec les règles | 76,50 % | 94,83 % |
| Précision macro | 51,76 % | 92,93 % |
| Rappel macro | 52,45 % | 96,58 % |
| F1 macro | 0,518 | 0,945 |
| F1 pondéré | 0,733 | 0,949 |
| N2 retrouvés | 0 / 719 | 703 / 719 |
| Précision N2 | 0 % | 97,64 % |
| Rappel N2 | 0 % | 97,77 % |
| F1 N2 | 0 | 0,977 |
| Faux positifs N2 | 74 | 17 |

Les effets intermédiaires sont disponibles dans le [tableau avant/après](evaluation/comparaison_n2/avant_apres.csv). Les variantes `augmente_27` et `augmente_7` isolent l’ajout des simulations puis la sélection de sept variables temporelles. Le modèle `apres` conserve quatre maxima. Le rappel de N0 diminue de 97,45 % à 92,41 %. Les alertes précoces restent à surveiller. La précision compte les prédictions correctes parmi celles émises pour une classe. Le rappel compte les cibles retrouvées. Le F1 est leur moyenne harmonique et le F1 macro donne le même poids aux quatre niveaux.

Le lissage est rejoué chronologiquement sur les fenêtres de test, avec remise à zéro à chaque vidéo. Le filtre initial appliqué au nouveau modèle (`apres_filtre_initial`) conserve 700 N2 avec 58 faux positifs. La nouvelle forêt garde déjà six secondes de mémoire. Avec un vote sur trois fenêtres, un coefficient de lissage de 0,5 et un maintien de 150 ms, la version `apres_lisse` retrouve 703 N2 et produit 18 faux positifs. L’ancienne version `avant_lisse` en retrouvait zéro avec 36 faux positifs. Ces nombres comptent des fenêtres, et plusieurs fenêtres adjacentes peuvent désigner une seule alerte.

**Limites.** Les 719 fenêtres de référence correspondent à quatre épisodes. Le premier sujet en concentre 718 sur trois hochements ou suites de hochements. Le second a une seule fenêtre N2 avant la montée à N3. Elle est reconnue en sortie brute puis ignorée par le vote. Le modèle lissé détecte donc trois épisodes sur quatre. Les essais et le choix des variantes utilisent les mêmes deux sujets. Cette comparaison exploratoire mesure l’accord avec les règles et ne démontre pas la fiabilité en conduite. La validation indépendante doit porter sur davantage de personnes annotées. Le mode par défaut utilise les règles. Le mode `compare` exécute le modèle final sur une vidéo potentiellement déjà apprise, sans servir à calculer ces scores hors sujet.

- [Matrices de confusion](evaluation/07_matrices_n2.png) et [précision, rappel et F1](evaluation/08_scores_n2.png)
- [Chronologie avec et sans lissage](evaluation/09_chronologie_n2.png) et [délais par épisode](evaluation/comparaison_n2/episodes_n2.csv)
- [Résultats par classe et par sujet](evaluation/comparaison_n2/par_niveau.csv). Les anciennes prédictions et le modèle sont conservés dans `sauvegarde_avant_n2/`.

Pour régénérer la comparaison avec les mesures déjà extraites, lancer ces commandes depuis la racine.

```powershell
python main.py --train
python evaluation.py
python demo.py
python -m unittest discover -s tests -v
```

Pour tester le modèle sur la webcam, utiliser `python main.py --mode webcam --strategy ml`.

### Reproduire les résultats

Après installation, `lancer_evaluation.bat` régénère le lot, le modèle et les livrables. Cette opération remplace les fichiers générés de même nom. L’état initial du code modifié, du modèle, du jeu de variables et des anciens résultats est conservé dans `sauvegarde_initiale/`. Pour exécuter les étapes séparément, depuis la racine du projet, utiliser les commandes suivantes.

```powershell
python main.py --mode baseline --fast --no-sound
python collecte.py --workers 2
python main.py --extract-features --metrics-dir data/mesures --train
python evaluation.py
python demo.py
python -m unittest discover -s tests -v
```

Les mesures image par image sont conservées dans `data/mesures`. Si les vidéos, le détecteur ou le filtre changent, refaire la collecte. Pour rejouer les graphiques sans modifier le protocole ni les données, exécuter les seules étapes `evaluation.py` et `demo.py`. La création des copies vidéo H.264 utilise le binaire fourni par imageio-ffmpeg. Les copies restent locales et muettes. Ne diffuser les vidéos qu’avec les autorisations nécessaires.

### Évaluation indépendante

Pour des essais complémentaires à l’arrêt et avec consentement, filmer chaque personne yeux ouverts, clignant des yeux puis les fermant volontairement. Varier les lunettes, l’éclairage et les occultations. Utiliser le même identifiant pour une personne dans tous les noms, par exemple `Sujet3_Femme_AvecLunettes_01.avi` et `Sujet3_Femme_SansLunettes_02.avi`. Les noms non reconnus sont traités comme des sujets distincts. Vérifier la colonne `subject` avant tout entraînement.

Deux personnes peuvent annoter séparément les intervalles sans regarder les prédictions, puis résoudre les désaccords. Utiliser `data/annotations.csv` avec l’en-tête `video,start_s,end_s,label`, le nom complet du fichier, les temps en secondes et le niveau 0, 1, 2 ou 3. Annoter explicitement le niveau 0. Les intervalles incluent le début et excluent la fin. Les trous restent inconnus. Ne pas combiner ce mode avec des dossiers de vidéos déjà étiquetées, qui ont priorité pour l’entraînement. Prévoir au moins deux sujets annotés pour la validation ML. Relancer extraction, entraînement et évaluation. Le champ `annotations` du JSON donne alors le nombre de mesures disponibles et les scores des règles sur ces intervalles. Il vaut `null` sans fichier. Les séquences de test personnelles et les annotations indépendantes ne sont pas fournies ici.

### Références et choix

| Approche | Repères | Utilité dans le projet |
|---|---|---|
| [MediaPipe Face Landmarker](https://ai.google.dev/edge/mediapipe/solutions/vision/face_landmarker) | 478 points 3D | Maillage dense et suivi vidéo, calcul de l’EAR, du MAR et de la pose sur CPU |
| [dlib, modèle à 68 points](https://dlib.net/face_landmark_detection.py.html) | 68 points 2D | Contours des yeux et des lèvres, estimation de pose avec un modèle 3D complémentaire |

MediaPipe est retenu pour le suivi vidéo intégré et la disponibilité des repères nécessaires dans un seul modèle local. Seul MediaPipe a fait l’objet de mesures de débit.

1. [Soukupová et Čech, 2016](https://cmp.felk.cvut.cz/ftp/articles/cech/Soukupova-CVWW-2016.pdf) définissent l’EAR et étudient sa trajectoire lors du clignement. Le projet reprend le rapport géométrique et applique des règles de durée calibrées.
2. [Abtahi et al., 2014](https://doi.org/10.1145/2557642.2563678) décrivent YawDD, une base pour étudier le bâillement. Une ouverture de bouche peut aussi accompagner la parole.
3. [Abe, 2023](https://pmc.ncbi.nlm.nih.gov/articles/PMC10108649/) discute les définitions et limites du PERCLOS. Ici, la variable historique `perclos` désigne une proportion d’images sous le seuil EAR personnel. La jauge en direct pondère par le temps sur 30 s, inclut les clignements, écarte les trous de plus de 250 ms et masque le résultat sous 1 s de suivi valide ou 60 % de couverture. Elle ne mesure pas directement une fermeture anatomique à 80 %.

---

## 1. Fonctionnalités couvertes

| Exigence | Implémentation |
|---|---|
| **R1** Acquisition vidéo | Webcam (`0`) ou fichier `.avi/.mp4/.mov/.mkv`, touche `q` pour quitter |
| **R2 / R3** Détection et EAR | MediaPipe Face Landmarker, affichage des yeux/bouche/contour/axe de tête, EAR numérique en direct |
| **R4** Clignement vs fermeture | Suivi temporel en ms et en frames : clignement 100–400 ms, fermeture prolongée ≥ 1 s |
| **R5 / R6 / R10** Alertes | HUD jaune/orange/rouge + bips asynchrones progressifs (thread dédié, sans bloquer les FPS) |
| **R7** Bâillements | MAR > 0,60 pendant plus de 2 s |
| **R8** Hochements | Chute du pitch par rapport à la référence calibrée, avec hystérésis et garde-fou sur le yaw |
| **R9** Calibration | 3 premières secondes : EAR moyen de référence, seuil dynamique à 78 %, pitch de référence |
| **R11** Journalisation | `logs/evenements_somnolence.csv` horodaté : `Heure, Événement, Niveau d'alerte` + contexte |
| **Task 2** | Vidéo annotée, courbe EAR haute résolution, rapport console, tableau comparatif avec/sans lunettes |
| **Hybridation** | Fenêtres glissantes, EAR normalisé, taux de fermeture, variations, statistiques ; RandomForest + StandardScaler ; EMA + vote majoritaire |

---

## 2. Structure du projet

```text
projet_pfa_detection_visage/          # racine du projet
├── requirements.txt
├── config.py                         # seuils, durées, landmarks, couleurs, chemins, features ML
├── main.py                           # webcam / vidéo / batch / baseline / ML / compare
├── train_model.py                    # extraction dataset + entraînement GroupKFold
├── src/
│   ├── __init__.py
│   ├── detector.py                   # MediaPipe, EAR, MAR, Head Pose, dessin
│   ├── calibrator.py                 # calibration automatique R9
│   ├── feature_engineer.py          # NOUVEAU : fenêtre glissante, PERCLOS, statistiques
│   ├── decision_engine.py            # machine 'baseline' R4/R7/R8/R10 + moteur 'ml'
│   ├── alert_manager.py              # HUD OpenCV + son asynchrone R5/R6
│   └── logger_analytics.py           # CSV R11 + courbes + rapports / comparaison
├── data/
│   ├── videos_brutes/                # 4 .avi (liens/hardlinks vers videos_brutes/)
│   └── dataset_features.csv        # dataset tabulaire des features temporelles
├── models/
│   ├── face_landmarker.task          # modèle MediaPipe (téléchargé automatiquement si absent)
│   └── drowsiness_model.pkl         # modèle RandomForest + scaler (entraîné via --train)
├── videos_brutes/                    # 4 séquences YawDD d'origine
├── resultats_task2/
├── logs/
│   └── evenements_somnolence.csv
├── lancer_webcam.bat
└── lancer_lot.bat
```

> Le dossier racine correspond au projet. Les modèles `face_landmarker.task` et `drowsiness_model.pkl` sont fournis ; s'ils sont absents, `detector.py` télécharge le premier automatiquement et `main.py --train` régénère le second.

---

## 3. Installation

### Prérequis
- Python 3.10+ (testé avec **Python 3.11**)
- Windows 10/11 (le son utilise `winsound` ; un bip terminal sert de secours sur Linux/macOS)
- Une webcam pour le mode direct

### Environnement virtuel recommandé

```bash
python -m venv .venv
.venv\Scripts\activate
pip install --upgrade pip
pip install -r requirements.txt
```

> `opencv-contrib-python` fournit `cv2` et est requis par MediaPipe. Ne pas installer `opencv-python` **et** `opencv-contrib-python` dans le même environnement.

### Vérification rapide

```bash
python -c "import cv2, mediapipe, numpy, matplotlib, pandas; print('OK', cv2.__version__, mediapipe.__version__)"
```

---

## 4. Utilisation

### 4.1 Mode webcam (index `0`)

```bash
python main.py --mode webcam
```

- La fenêtre s'ouvre, la calibration démarre automatiquement.
- **Gardez les yeux ouverts et la tête droite pendant 3 secondes.**
- `Q` : quitter proprement.
- `R` : relancer la calibration (utile si le conducteur change de position).

Sous Windows, double-cliquez aussi sur `lancer_webcam.bat`.

### 4.2 Vidéo unique

```bash
python main.py --mode video --source videos_brutes/Sujet1_Homme_SansLunettes.avi --show
```

Sans `--show`, le traitement est headless (aucune fenêtre) et les fichiers sont quand même générés :

```bash
python main.py --mode video --source videos_brutes/Sujet1_Homme_SansLunettes.avi
```

### 4.3 Batch : les 4 vidéos + tableau comparatif

```bash
python main.py --mode baseline
```

Par défaut (sans argument), le mode batch est lancé :

```bash
python main.py
```

Pour l'architecture hybride, les modes sont :

```bash
python main.py --mode baseline
python main.py --mode ml
python main.py --mode compare --source videos_brutes/Sujet1_Homme_SansLunettes.avi
```

Pour visualiser le traitement en direct (lecture au rythme réel) :

```bash
python main.py --mode batch --show
```

Double-clic Windows : `lancer_lot.bat`.

### 4.4 Options utiles

| Option | Effet |
|---|---|
| `--show` | Affiche la fenêtre OpenCV (Q = quitter, R = recalibrer) |
| `--fast` | Désactive le calage sur le temps réel de la vidéo |
| `--no-sound` | Désactive les alertes sonores |
| `--no-video` | Ne pas écrire la vidéo annotée |
| `--no-plot` | Ne pas générer les courbes PNG |
| `--max-frames N` | Traite seulement N frames (tests rapides ; prévoir > 100 pour la calibration) |
| `--camera N` | Index de webcam (défaut `0`) |
| `--videos ...` | Sous-ensemble de vidéos pour le batch |
| `--strategy {baseline,ml}` | Force la stratégie (sinon déduite de `--mode`) |
| `--extract-features` | Génère `data/dataset_features.csv` |
| `--train` | Entraîne le modèle ML et sauvegarde `models/drowsiness_model.pkl` |
| `--run-after-training` | Continue l'analyse après entraînement |
| `--metrics-dir <dir>` | Utilise des caches `_metrics_*.csv` pour accélérer l'extraction |

Exemples :

```bash
python main.py --mode video --source videos_brutes/Sujet2_Femme_AvecLunettes.avi --show --fast
python main.py --mode batch --no-sound --no-video
python main.py --mode video --source 0
```

> En mode vidéo headless, le son est désactivé par défaut pour ne pas surprendre l'utilisateur. Les niveaux d'alerte restent journalisés. Utilisez `--show` (ou le mode webcam) pour le retour sonore en direct.

---

## 5. Architecture hybride : Baseline vs ML

L'architecture conserve le moteur **baseline** basé sur les règles temporelles (R4/R7/R8/R10) et ajoute un moteur **ML** entraîné sur des fenêtres glissantes.

### 5.1 Feature engineering

Sur une fenêtre de `WINDOW_SIZE` frames (défaut 45), le module `src/feature_engineer.py` produit :

- `ear_norm_mean`, `ear_norm_std`, `ear_norm_min`, `ear_norm_max` : statistiques de l'EAR normalisé par l'EAR de référence ;
- `mar_mean`, `mar_std`, `mar_min`, `mar_max` : statistiques du MAR ;
- `pitch_rel_mean`, `pitch_rel_std`, `pitch_rel_min`, `pitch_rel_max` : statistiques du pitch relatif ;
- `perclos` : proportion de la fenêtre valide avec EAR < seuil calibré ;
- `delta_ear`, `delta_mar`, `delta_pitch` : vitesses / dérivées ;
- `ear_norm_slope`, `mar_slope` : pentes de tendance ;
- `mouth_open_ratio`, `face_valid_ratio` : robustesse de la fenêtre.

### 5.2 Entraînement

```bash
python main.py --extract-features
python main.py --train
```

Les pseudo-labels par défaut sont produits par le moteur baseline. Remplacez ce comportement par des annotations réelles via `data/videos_labellees/` ou `data/annotations.csv`.

Le modèle est un `Pipeline` sklearn (`StandardScaler` + `RandomForestClassifier`) sauvegardé dans `models/drowsiness_model.pkl`.

### 5.3 Moteurs et raffinage

- `--mode baseline` : exécution uniquement avec les règles ;
- `--mode ml` : exécution avec le modèle et les paramètres de lissage enregistrés avec lui (`ML_PEAK_FILTER` pour la forêt à quatre variables) ;
- `--mode compare --source <video>` : exécute baseline puis ML sur la même vidéo et écrit le rapport/comparaison.

Le ML mappe les classes `0..3` vers les niveaux d'alerte `0..3` (`ML_PROB_LEVEL_MAP`).

---

## 6. Indicateurs et formules

### 6.1 EAR — Eye Aspect Ratio

Pour chaque œil, à partir des 6 landmarks MediaPipe :

```text
EAR = (||p2 - p6|| + ||p3 - p5||) / (2 * ||p1 - p4||)
```

- Œil droit : `[33, 160, 158, 133, 153, 144]`
- Œil gauche : `[362, 385, 387, 263, 373, 380]`
- EAR final = moyenne des deux yeux.

### 6.2 MAR — Mouth Aspect Ratio

```text
MAR = (||p2-p8|| + ||p3-p7|| + ||p4-p6||) / (2 * ||p1-p5||)
```

avec les points internes de la bouche `[78, 82, 13, 312, 308, 317, 14, 87]`. La somme de trois distances verticales est divisée par deux fois la largeur interne de la bouche. Seuil de bâillement : **0,60** pendant **2 s**.

### 6.3 Pitch — Head Pose

`cv2.solvePnP` utilise 6 points 3D/2D : bout du nez, menton, coins externes des yeux, coins de la bouche. Le repère retenu (X droite, Y bas, Z avant) fait **diminuer le pitch lorsque la tête se baisse**. La référence `pitch_ref` est calibrée, puis le système surveille :

```text
chute = pitch_ref - pitch
```

Un hochement modéré est détecté à partir de **12°** pendant **0,8 s**, un hochement prononcé à **18°** pendant **0,8 s**, avec un garde-fou sur l'écart de yaw (≤ 32°) et un filtre EMA pour limiter le bruit.

### 6.4 Calibration R9

Pendant les 3 premières secondes :

- collecte des EAR avec yeux ouverts et des pitchs avec pose valide ;
- **moyenne élaguée** des EAR pour écarter les clignements (la référence reste une moyenne, mais robuste) ;
- seuil dynamique = **0,78 × EAR moyen** ;
- pitch de référence = médiane des pitchs ;
- si trop peu d'échantillons (visage absent), la calibration est prolongée jusqu'à 9 s puis des valeurs de secours sont utilisées.

Exemple de calibration mesurée sur `Sujet1_Homme_SansLunettes.avi` : EAR ref = **0,275**, seuil = **0,215**, pitch ref = **+8,7°**.

---

## 7. Machine à états et alertes progressives

| Niveau | Déclencheur | Visuel | Son |
|---|---|---|---|
| **0 — Éveillé** | Aucun signe | Bordure verte, bandeau « ÉVEILLÉ » | Aucun |
| **1 — Fatigue précoce** | Bâillement > 2 s, clignement lent 0,4–1 s, hochement modéré | Bandeau **jaune** | Bip doux (720 Hz, 110 ms), rappel toutes les 8 s |
| **2 — Alerte élevée** | Fermeture des yeux ≥ 1 s ou hochement prononcé | Bandeau **orange** | Double tonalité répétée toutes les 2,6 s |
| **3 — Danger critique** | Fermeture ≥ 2 s **ou** cumul de 2 signes proches (fenêtre 3 s) | Bandeau **rouge clignotant**, vignette rouge | Alarme alternée répétée toutes les 0,55 s jusqu'au retour à l'éveil |

Après disparition des signes, le niveau est maintenu quelques instants (1,5 s / 2,2 s / 2,5 s) pour éviter le clignotement intempestif des alertes. Le maintien ne constitue pas une confirmation de l’état réel du conducteur.

Le son est joué dans un **thread dédié** : `winsound.Beep` ne bloque jamais la boucle vidéo. Sur les plateformes sans `winsound`, un bip terminal est utilisé.

---

## 8. Journalisation R11

Fichier : `logs/evenements_somnolence.csv` (UTF-8 avec BOM, compatible Excel).

Colonnes :

```text
Heure,Événement,Niveau d'alerte,Strategie,Session,Sujet,Video,Temps_video_s,Duree_ms,Details
```

- `Heure` : horodatage local avec millisecondes ;
- `Événement` : `CLIGNEMENT_NORMAL`, `CLIGNEMENT_LENT`, `FERMETURE_PROLONGEE`, `FERMETURE_CRITIQUE`, `BAILLEMENT`, `HOCHEMENT_TETE`, `ALERTE_NIVEAU_1/2/3`, `DESESCALADE_NIVEAU_2`, `RETOUR_EVEIL`, `DEBUT_ANALYSE`, `CALIBRATION_TERMINEE`, `FIN_ANALYSE` ;
- `Niveau d'alerte` : `AUCUN`, `NIVEAU 1`, `NIVEAU 2`, `NIVEAU 3` ;
- colonnes supplémentaires de contexte (session, sujet, vidéo, temps, durée, détails).

Les événements d'alerte et les épisodes physiologiques sont tous journalisés ; un clignement normal est conservé pour l'analyse mais reste au niveau `AUCUN`.

---

## 9. Livrables Task 2

Pour chaque vidéo analysée, dans `resultats_task2/` :

1. **Vidéo annotée** : `<nom>_annotee.mp4`
   - maillage des yeux et de la bouche, axe de tête, EAR/MAR/pitch, niveau d'alerte, jauges de fermeture/bâillement.
2. **Courbe haute résolution** : `<nom>_courbe_ear.png` (200 dpi)
   - EAR avec zone de calibration, seuil dynamique, EAR moyen, EAR minimal ;
   - MAR avec seuil de bâillement et épisodes ;
   - pitch avec référence et seuils de hochement ;
   - courbe du niveau d'alerte.
3. **Rapport texte** : `rapport_<nom>.txt` (également affiché en console)
   - EAR moyen yeux ouverts, seuil calibré, EAR minimal ;
   - nombre de clignements normaux, durée moyenne en **ms** et en **frames** ;
   - clignements lents et épisodes de fermeture prolongée ;
   - bâillements, hochements, alertes N1/N2/N3, niveau maximal.

En mode batch :

4. `tableau_comparatif.csv` et `tableau_comparatif.png` : comparaison des 4 vidéos (sujet, lunettes, EAR, seuil, clignements, fermetures, bâillements, hochements, alertes, niveau max).
5. `tableau_comparatif_synthese.csv` : moyenne des indicateurs par condition **Avec / Sans lunettes**.

En mode compare / ML :

6. `comparaison_baseline_ml.csv` / `.txt` / `.png` : résumé comparatif des deux stratégies pour une vidéo source.
7. `comparaison_niveaux_baseline_ml.png` : niveaux d'alerte superposés dans le temps.
8. `rapport_<video>_ml.txt`, `<video>_ml_courbe_ear.png` : livrables propres au mode ML.

---

## 10. Performances et limites

- Sur les quatre vidéos 640 × 480, le traitement par règles avec annotation et encodage atteint **35,6 à 39,0 images/s** sur cette machine. Le débit du mode ML sur la séquence du sujet 1 sans lunettes est indiqué dans le rapport texte de la vidéo, sans encodage. La vitesse webcam et les alertes sonores n’ont pas été mesurées pendant cet essai.
- Le système est prévu pour un seul visage (`num_faces=1`).
- La qualité de l'EAR dépend de la luminosité et des reflets sur les lunettes ; la calibration par sujet compense les écarts de morphologie.
- Le pitch peut être bruité lorsque la tête est fortement tournée : un garde-fou sur le yaw et un filtre EMA limitent les faux hochements.
- La perte du visage et un contraste oculaire insuffisant suspendent la mesure. Certaines occlusions peuvent néanmoins tromper les repères.
- Pour un usage embarqué réel, prévoir un éclairage infrarouge et une validation sur un plus grand nombre de conducteurs.

---

## 11. Dépannage

| Problème | Solution |
|---|---|
| `ModuleNotFoundError: mediapipe` | `pip install -r requirements.txt` |
| `Modele MediaPipe introuvable` | Vérifier la connexion Internet ou placer manuellement `face_landmarker.task` dans `models/` |
| `Modele ML` | Générer avec `python main.py --extract-features --train`, puis vérifier `models/drowsiness_model.pkl` |
| Webcam non ouverte | Fermer les autres applications utilisant la caméra ; essayer `--camera 1` |
| Pas de son | Vérifier le volume Windows ; tester `python -c "import winsound; winsound.Beep(800,200)"` |
| Vidéo annotée illisible | Utiliser un lecteur supportant MP4V (VLC) ; le fichier est généré en `.mp4` |
| FPS trop bas | Utiliser `--no-video`, fermer les applications lourdes ; `SHOW_FULL_MESH=False` est déjà le réglage par défaut |
| Caractères accentués du CSV | Ouvrir avec Excel (UTF-8 BOM) ou `pandas.read_csv(..., encoding='utf-8-sig')` |

---

## 12. Perspectives

- Étudier le regard et valider la jauge de fermeture par des annotations indépendantes ;
- Comparer le modèle temporel à d’autres méthodes sur un jeu annoté ;
- Enregistrer un extrait vidéo autour des événements critiques ;
- Ajouter une alerte vibrante via un actionneur externe ;
- Valider sur d'autres datasets et en conditions nocturnes.

---

**Auteur :** projet PFA — Vision par ordinateur / Génie logiciel Python  
**Données :** YawDD (vue tableau de bord), 4 séquences de test.
