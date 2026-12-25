# Clôture locale du PFA DMD

## Résultats locaux

Les 25 tests DMD passent. L’API conserve un niveau nul (`None`) pendant cinq pertes de suivi puis redémarre la temporisation. Le checkpoint du pli 1 est retenu à 3 FPS, seuil 0,50 et temporisation 0,60 s.

Le rejeu P1 détecte 12/12 fermetures d’au moins 1 s sur les sujets 1 et 9. Les 4 fausses alertes concernent le sujet 1. Les transitions exclues limitent la portée de ce rejeu. [Rapport P1](../dmd_episodes/summary.md)

## Validation locale CUDA — 7 plis par conducteur

RTX A3000 12 Go, PyTorch 2.9.1+cu128, 16 époques par pli. Groupes et SHA-256 vérifiés sur les sept plis. F1-macro moyen par conducteur : 0,926. [Archive](20261225T124004432296Z.zip) · [Synthèse](20261225T124004432296Z/summary.md)

Le sujet 5 en validation a conduit au choix des paramètres P1. Le rappel de validation des fermetures ≥ 1 s atteint 100 %, ce qui active `subject_1/best.pt`. [Détail du sujet 1](subject_1.md) · [JSON](subject_1.json)

| Sujet 1, même checkpoint | Avant | Après | Écart |
|---|---:|---:|---:|
| Fausses alertes | 7 | 7 | 0 |
| Fausses alertes/h extrapolées | 136,853 | 136,853 | 0 |
| Rappel ≥ 1 s | 6/6 | 6/6 | 0 point |

La calibration initiale apporte un gain nul sur ce pli. À 0,50, le nouveau checkpoint produit 3 fausses alertes supplémentaires par rapport au modèle historique P1 (7 contre 4). Les groupes d’apprentissage diffèrent. Le taux horaire repose sur environ 184 s de vidéo.

## Comparaison exploratoire des seuils sur les sept plis

Rejeu des prédictions de test archivées à 3 FPS, avec 0,60 s de temporisation et le même checkpoint par conducteur. Le taux total divise le nombre d’alertes par les 1 469 s cumulées des vidéos.

| Sujet | Fausses alertes 0,50 → 0,70 | Fausses alertes/h 0,50 → 0,70 | Rappel ≥ 1 s 0,50 → 0,70 |
|---|---:|---:|---:|
| 1 | 7 → 3 | 136,85 → 58,65 | 6/6 → 6/6 |
| 5 | 0 → 0 | 0 → 0 | 4/4 → 4/4 |
| 6 | 0 → 0 | 0 → 0 | 1/1 → 1/1 |
| 7 | 1 → 0 | 19,82 → 0 | 9/9 → 9/9 |
| 9 | 0 → 0 | 0 → 0 | 6/6 → 6/6 |
| 10 | 1 → 1 | 9,34 → 9,34 | 24/24 → 24/24 |
| 13 | 0 → 0 | 0 → 0 | 1/1 → 1/1 |
| **Total** | **9 → 4** | **22,05 → 9,80** | **51/51 → 51/51** |

Le seuil 0,70 a été choisi après examen des erreurs du sujet 1. Le gain reste exploratoire et demande une confirmation sur de nouveaux conducteurs. L’API conserve 0,50 par défaut. Pour un essai explicite, utiliser `predict_video_or_frames(video, threshold=0.70)`. Ce paramètre fixe le seuil de décision. Le checkpoint, la cadence et la temporisation restent ceux sélectionnés par le chargeur.

## Limites

Le sujet 1 est le seul porteur de lunettes. Son identité et l’effet des lunettes restent confondus. À 3 FPS, la grille manque 4 des 63 fermetures annotées avant classification. Les alertes restent à évaluer en vidéo continue.
