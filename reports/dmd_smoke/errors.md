# DMD · smoke · époque 1

Classe positive : `eyes_state/close`. Les scores portent sur les recadrages exploitables.
Les images proches d'un même conducteur sont corrélées.

| Groupe | Images | Positives | FP | FN | Précision + | Rappel + | F1 macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test | 839 | 137 | 702 | 0 | 0.163 | 1.000 | 0.140 |
| Sujet 1 | 429 | 69 | 360 | 0 | 0.161 | 1.000 | 0.139 |
| Sujet 9 | 410 | 68 | 342 | 0 | 0.166 | 1.000 | 0.142 |
| Lunettes True | 429 | 69 | 360 | 0 | 0.161 | 1.000 | 0.139 |
| Lunettes False | 410 | 68 | 342 | 0 | 0.166 | 1.000 | 0.142 |

FP = fermeture prédite sur des yeux ouverts. FN = fermeture manquée.
Une précision sans prédiction positive vaut zéro par convention.
Voir `errors.csv` pour retrouver chaque erreur par session et horodatage.
Les groupes lunettes et conducteur se confondent si chaque groupe ne contient qu'une personne. Aucune conclusion causale sur les lunettes n'est possible.
Ce classifieur image par image ne mesure pas la somnolence temporelle.
