# Feuille de route FetoVision

Cette liste prépare le travail à partir de l'archive fournie et du cahier des charges
version 1.0. La présence de code ne signifie pas qu'une exigence est validée.
Les responsables et les dates seront attribués pendant le cadrage.

| Priorité | Travail | Critère de fin |
| --- | --- | --- |
| P0 | Aligner le cahier des charges sur la décision from scratch | OS6 et les choix techniques décrivent des poids aléatoires ; comparaison d'architectures définie |
| P0 | Reproduire l'environnement et les tests synthétiques | Tests Python et build frontend réussis ; exécution d'entraînement, export ONNX et inférence documentée |
| P0 | Auditer les données et les découpages (R1, ENF-06) | Licences documentées, séparation par patiente, absence de doublons entre train/validation/test |
| P1 | Établir la baseline M1 (EF-03, EF-04) | Classification from scratch, F1 macro et matrice de confusion ; test externe africain et rejet des images douteuses évalués |
| P1 | Établir la baseline M2 (EF-05) | Segmentation from scratch ; Dice, distance de Hausdorff et erreurs PC/BIP en mm mesurés |
| P1 | Développer la biométrie abdominale M3 (EF-06) | Choix d'image, segmentation et erreur PA en mm évalués |
| P1 | Compléter M4 (EF-07, EF-08) | Vérifier les calculs et ajouter les références INTERGROWTH-21st prévues ; la base actuelle utilise les percentiles Hadlock |
| P1 | Compléter la validation et l'audit M7 (OS5, ENF-04) | Validation/correction/rejet, rôles et journal horodaté testés ; version du modèle conservée |
| P1 | Compléter le prétraitement et le flux DICOM (EF-01, EF-02, ENF-09) | Anonymisation, calibration et échange Orthanc démontrés |
| P1 | Préparer M5 et l'explicabilité (EF-09, EF-12) | Mesures des ventricules, alertes et explications évaluées sur un jeu réservé au test |
| P2 | Évaluer la preuve de concept d'anomalies (EF-10) | Regroupement des augmentations par image d'origine et limites de provenance documentés |
| P2 | Évaluer M6, option premier trimestre (EF-11) | Architecture from scratch et métriques sur un jeu externe documentées |
| P1 | Finaliser la recette et le déploiement | Scénario tête + abdomen + rejet hors plan + validation + PDF ; Docker Compose vérifié |

## Jalons indicatifs du cahier des charges

- J1, fin S2 : cadrage et cahier des charges révisé validés.
- J2, fin S5 : baselines M1 et M2 mesurées.
- J3, fin S13 : modules essentiels intégrés et scénario de recette passé.
- J4, S16 : rapport, présentation et démonstration remis.

Les semaines sont relatives au début du projet ; aucune date calendaire n'est imposée.

## Références du dépôt

- [Décision from scratch](decisions/0001-from-scratch.md)
- [Cahier des charges original](specifications/Cahier_des_charges_FetoVision.pdf)
- [Guide de contribution](../CONTRIBUTING.md)
