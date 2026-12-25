# DMD · baseline · époque 2

Classe positive : `eyes_state/close`. Les scores portent sur les recadrages exploitables.
Les images proches d'un même conducteur sont corrélées.

| Groupe | Images | Positives | FP | FN | Précision + | Rappel + | F1 macro |
|---|---:|---:|---:|---:|---:|---:|---:|
| Test | 839 | 137 | 27 | 1 | 0.834 | 0.993 | 0.943 |
| Sujet 1 | 429 | 69 | 27 | 0 | 0.719 | 1.000 | 0.899 |
| Sujet 9 | 410 | 68 | 0 | 1 | 1.000 | 0.985 | 0.996 |
| Lunettes True | 429 | 69 | 27 | 0 | 0.719 | 1.000 | 0.899 |
| Lunettes False | 410 | 68 | 0 | 1 | 1.000 | 0.985 | 0.996 |

FP = fermeture prédite sur des yeux ouverts. FN = fermeture manquée.
Une précision sans prédiction positive vaut zéro par convention.
Voir `errors.csv` pour retrouver chaque erreur par session et horodatage.
Les groupes lunettes et conducteur se confondent si chaque groupe ne contient qu'une personne. Aucune conclusion causale sur les lunettes n'est possible.
Ce classifieur image par image ne mesure pas la somnolence temporelle.
