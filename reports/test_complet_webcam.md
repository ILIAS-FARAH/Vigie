# Test du PFA en mode webcam

Essais du 28 décembre 2026 sur le code local après le réglage de sensibilité. Le périmètre couvre le moteur webcam à règles, le chemin optionnel Random Forest et l’API DMD. Les AVI historiques servent au rejeu technique. Leur CSV d’annotation humaine est en `todo`.

## Résultats vérifiés

| Contrôle | Résultat |
|---|---|
| Suite automatisée existante | 46 tests réussis, dont 25 DMD. |
| Webcam 0 | 206 images sur 206 lisibles en 8,04 s, à 640 × 480. Le détecteur a trouvé un visage sur les 206 images. |
| Application webcam complète | Capture, calibration, fenêtre OpenCV et journal de début et fin opérationnels sur 280 images. Environ 12,7 FPS pendant le rejeu parallèle, avec 236 images calibrées à N0. |
| Fermetures contrôlées | Clignements de 240, 480 et 720 ms sans alerte. Sur une fermeture continue avec des mesures toutes les 40 ms, N1 à 800 ms, N2 à 1 000 ms, N3 à 2 000 ms. |
| Rotation et combinaison | Une rotation de 45° bloque le hochement. Un véritable cycle passe à N2 dans l’essai simulé. Une fermeture de 480 ms associée à un bâillement ne fait pas monter le niveau au-delà de N1. Une fermeture de 880 ms associée au bâillement atteint N3. |
| API DMD sur RTX A3000 | Les quatre AVI donnent 1 058 images analysées par seuil à 3 FPS. Aucune perte sur les AVI. Quatre débuts d’alerte aux seuils 0,50 et 0,70, répartis de la même façon entre les AVI (0, 2, 2, 0). Sur `Sujet1_Homme_SansLunettes.avi`, deux images sont à N3 au seuil 0,50, tandis que le maximum est N2 au seuil 0,70. Les douze images noires échantillonnées produisent `TRACKING_LOST` avec `level=null`. |
| Archive et rapports DMD | La commande de vérification confirme le SHA-256 du ZIP de référence. Les empreintes du ZIP et de `subject_1.md` et `subject_1.json` sont identiques avant et après l’inférence. |
| Groupes DMD | Aucun conducteur partagé entre train, validation et test dans `data/processed/samples.csv`. Les sept entrées de calibration sont lisibles. Le sujet 6 utilise le repli P1 car le candidat atteint 8/9 sur les épisodes longs de validation. |
| Dépendances | `pip check` ne signale aucun conflit dans le venv utilisé pour les tests. Le Python global du lanceur importe OpenCV, MediaPipe, pandas et joblib sur ce poste. |

La sonde de 206 images a observé un maximum N3. Le cycle complet de 280 images est resté N0. Ces captures étaient sans scénario humain annoté. Elles vérifient l’acquisition et l’exécution, et le N3 de la sonde reste de cause indéterminée.

## Rejeu des quatre AVI historiques

Les mêmes mesures MediaPipe, obtenues à 30 FPS, alimentent les deux profils de règles et le modèle Random Forest livré. Le profil initial utilise un ratio EAR de 78 % et le profil webcam 60 %. La comparaison inclut également le déclenchement N1 plus tardif et la récupération plus rapide du profil webcam. Un début d’alerte est une transition depuis N0 vers un niveau supérieur.

| Séquence | Images suivies | Débuts d’alerte, initial → webcam | Images N3, initial → webcam | Débuts d’alerte RF | Détecteur médiane/p95 |
|---|---:|---:|---:|---:|---:|
| Sujet 1 avec lunettes | 2 576 / 2 576 | 3 → 3 | 612 → 85 | 3 | 17,6 / 29,8 ms |
| Sujet 1 sans lunettes | 2 189 / 2 190 | 5 → 7 | 407 → 138 | 5 | 21,7 / 30,9 ms |
| Sujet 2 avec lunettes | 3 057 / 3 057 | 6 → 4 | 412 → 164 | 6 | 20,5 / 31,1 ms |
| Sujet 2 sans lunettes | 2 741 / 2 741 | 3 → 3 | 569 → 376 | 3 | 15,6 / 20,4 ms |
| **Total** | **10 563 / 10 564** | **17 → 17** | **2 000 → 763** | **17** | |

Le temps N3 passe de 66,7 à 25,4 s, soit environ 62 % de moins. La durée tous niveaux d’alerte confondus passe de 140,5 à 95,5 s. Les fermetures que les règles classent à au moins une seconde passent de 6 à 3. Ces sorties signalent un changement de sensibilité et de durée des alertes. Elles ne permettent pas de déterminer quelles fermetures ou alertes étaient correctes.

Pour deux extraits du sujet 1, avec et sans lunettes, les images des neuf dernières secondes sont assombries à 25 % de l’intensité d’origine. Le détecteur suit les 842 images de ces deux essais, dont 540 assombries. En remplaçant ces 540 images par du noir complet, le détecteur refuse toutes les images noires et aucun départ d’alerte n’apparaît. Ce test couvre la disparition du visage. Les reflets et les occultations partielles texturées restent à valider.

## Problèmes reproduits

| Priorité | Problème | Reproduction et résultat |
|---|---|---|
| Élevée | Un seul œil peut suffire à déclencher N3 | Un EAR gauche de 0,10 et droit de 0,27 donne une moyenne de 0,185, sous le seuil de 0,192. Le moteur déclare les yeux fermés et monte à N3 avec ce signal maintenu. Le même effet peut survenir si un seul œil est mal suivi. [Détecteur](../src/detector.py#L225) et [moteur](../src/decision_engine.py#L210) |
| Élevée | Hochement validé avant la remontée | Un pitch maintenu à −22° face caméra suffit à produire N2 après 800 ms. Rendre ensuite la pose invalide peut aussi journaliser un hochement sans remontée observée. [Moteur](../src/decision_engine.py#L389) |
| Élevée | Alerte maintenue après la perte du visage | Après un N2 de tête, le niveau reste à N2 jusqu’à au moins 2,8 s après la disparition du visage dans le test. Le journal clôture un hochement lors de la perte. Lors d’une perte après une alerte oculaire, le niveau finit par passer à N0 avec un événement `RETOUR_EVEIL`, alors que le visage reste absent. L’interface affiche déjà l’absence de visage. [Moteur](../src/decision_engine.py#L585) et [application](../main.py#L243) |
| Élevée | Une fermeture n’est plus détectée si la cadence devient trop faible | Toutes les mesures indiquent les yeux fermés. À 6 FPS, le moteur monte à N3. À 3 FPS avec 333 ms entre images, chaque intervalle dépasse la limite de 250 ms et le niveau reste à N0. Ce test vise le moteur webcam, tandis que le minuteur DMD valide l’enchaînement N1/N2/N3 à 3 FPS. [Moteur](../src/decision_engine.py#L199) et [configuration](../config.py#L118) |
| Modérée | Ouvertures de bouche discontinues agrégées | Des ouvertures simulées de 200 ms séparées par 240 ms de bouche fermée atteignent N1 à 2,2 s. Chaque interruption est plus courte que les 350 ms nécessaires pour terminer l’épisode. Ce scénario reproduit une confusion possible avec la parole. [Moteur](../src/decision_engine.py#L326) |
| Modérée | Une tonalité peut partir après la fin de l’alerte | Haut-parleur remplacé par une fonction de mesure. En basculant à N0 pendant la première tonalité, le code demande encore la deuxième tonalité pour N2 et N3. Le bip N1 ne se duplique pas dans l’essai. [Gestion du son](../src/alert_manager.py#L68) |
| Modérée | Calibration de secours sans visage observé | Après 9 s sans visage, la calibration valide une référence de secours et un seuil de 0,180. Le moteur peut ensuite classer un signal stable à 0,170 en fermeture critique. L’origine de ces mesures reste inconnue sans référence personnelle. [Calibration](../src/calibrator.py#L60) |
| Modérée | Mémoire croissante en session longue | L’enregistreur conserve toutes les mesures en mémoire, y compris avec les courbes désactivées. Avec 30 000 lignes simulées, environ 15,6 Mio d’allocations Python restent actives avant conversion en DataFrame, soit 20 min à 25 FPS. [Collecte](../main.py#L256) et [enregistreur](../src/logger_analytics.py#L180) |
| Modérée | Le seuil du pli dépend de l’argument de l’appel DMD | Le seuil global de 0,50 est attendu par défaut. Pour le sujet 13, l’API conserve le modèle du pli et sa temporisation de 0,80 s, mais utilise 0,50 quand l’appel ne précise aucun seuil. Pour rejouer la calibration complète de ce pli, l’appel doit fournir 0,65 explicitement. [API](../src/api/predict.py#L36) |
| Faible | Cadence de flux non finie mal rejetée par l’API DMD | Un flux avec `fps=NaN` est accepté. Avec `fps=inf`, l’erreur arrive au calcul de l’index au lieu de signaler une cadence invalide à l’entrée. [API](../src/api/predict.py#L65) |

## Reproduction et limites

```powershell
.\.venv\Scripts\python.exe -B -m pytest tests -q -p no:cacheprovider
```

Les tests ciblés alimentent `DecisionEngine` avec des objets `FaceMetrics` à 40 ms d’intervalle, avec un EAR de référence de 0,32 et un seuil de 0,192, sauf pour les essais de cadence et de calibration. Les cas audio substituent la fonction d’émission de tonalité et changent le niveau pendant le premier appel. Les mesures de cadence et de temps de traitement ont été prises pendant des tâches concurrentes. Elles dépendent du poste et de sa charge.

Le taux réel de fausses alertes, le rappel en webcam et la latence entre le début réel d’une fermeture et le bip audible restent indéterminés. Les deux captures webcam n’étaient pas annotées et aucune image n’a été conservée. Les essais ne couvrent pas la conduite réelle.
