# Calibration hors conducteur

Référence par pli : même checkpoint, seuil 0,5, temporisation 0,60 s et 3 FPS.
Rejeu sur états stables. Les transitions inconnues et pertes de suivi réinitialisent le compteur.

| Sujet | Seuil | Tempo (s) | FPS | Fausses alertes réf. → calibré | Rappel ≥ 1 s réf. → calibré |
|---|---:|---:|---:|---|---|
| 1 | 0.5 | 0.6 | 3 | 7 → 7 | 100.0% → 100.0% |
| 5 | 0.5 | 0.6 | 3 | 0 → 0 | 100.0% → 100.0% |
| 6 | 0.5 | 0.6 | 3 | 0 → 0 | 100.0% → 100.0% |
| 7 | 0.5 | 0.6 | 3 | 1 → 1 | 100.0% → 100.0% |
| 9 | 0.5 | 0.6 | 3 | 0 → 0 | 100.0% → 100.0% |
| 10 | 0.5 | 0.6 | 3 | 1 → 1 | 100.0% → 100.0% |
| 13 | 0.65 | 0.8 | 3 | 0 → 0 | 100.0% → 100.0% |

F1-macro moyen par conducteur : 0.926.
Sujet 1 : 7 fausses alertes. Le rejeu P1 en comptait 4. La comparaison de calibration dans le tableau conserve le même checkpoint dans chaque pli.
