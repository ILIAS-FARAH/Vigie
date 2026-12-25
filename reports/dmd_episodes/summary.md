# DMD — Rejeu historique des fermetures

Grille à 3 FPS. Alerte après 0,60 s de fermeture continue, une fois par série.
Toute ouverture, perte de suivi, transition inconnue ou interruption > 0,35 s réinitialise le compteur.
Les prédictions sont reconstituées avec samples.csv et errors.csv. Les annotations servent à identifier les transitions exclues. Les images stables absentes sont assimilées à TRACKING_LOST.
Ce rejeu partiel dépend des annotations. Les alertes en vidéo continue restent à mesurer.

| Durée (s) | Épisodes | Couverts | Détectés | Rappel | Délai p95 (s) |
|---|---:|---:|---:|---:|---:|
| Total | 63 | 59 | 15 | 23.8% | 1.055 |
| < 0.35 | 21 | 17 | 0 | 0.0% | N/A |
| 0.35 - < 1 | 30 | 30 | 3 | 10.0% | 0.837 |
| >= 1 | 12 | 12 | 12 | 100.0% | 1.095 |

4 déclenchements non appariés sur 361.96 s de vidéos, soit 39.78 par heure extrapolée.
Appariement unique au début d’alerte dans un intervalle annoté inclusif. Le délai va du début annoté au déclenchement, sur les seuls épisodes détectés.

## Séquences d’erreurs regroupées par écarts ≤ 0,35 s

| Sujet | Début (s) | Fin (s) | Erreurs | Déclenchements (s) |
|---|---:|---:|---:|---|
| 1 | 1.680 | 1.680 | 1 | — |
| 1 | 6.317 | 6.317 | 1 | — |
| 1 | 7.997 | 9.341 | 5 | 8.669 |
| 1 | 10.013 | 10.652 | 3 | 10.652 |
| 1 | 11.996 | 12.668 | 3 | 12.668 |
| 1 | 47.681 | 47.681 | 1 | — |
| 1 | 79.671 | 80.679 | 4 | 80.343 |
| 1 | 82.325 | 82.325 | 1 | — |
| 1 | 93.985 | 93.985 | 1 | — |
| 1 | 106.015 | 106.317 | 2 | — |
| 1 | 146.001 | 146.001 | 1 | — |
| 1 | 148.992 | 149.328 | 2 | — |
| 1 | 150.000 | 150.000 | 1 | — |
| 1 | 164.987 | 164.987 | 1 | — |
| 9 | 99.664 | 99.664 | 1 | — |
