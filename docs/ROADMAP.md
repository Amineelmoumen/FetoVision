# Feuille de route FetoVision

Cette liste prépare le travail à partir du dépôt et du cahier des charges version 2.1.
La présence de code ne signifie pas qu'une exigence est validée.
Les responsables et les dates seront attribués pendant le cadrage.

## Fait (8 octobre 2026)

- Cahier des charges rectifié (v2.0, Markdown + PDF) : pile FastAPI + Streamlit, règle
  from scratch (OS6, 8.6, 9.2), données vérifiées, planning et livrables.
- Interface praticien en Streamlit à la place de React (décision 0002), testée contre l'API.
- Dossier `data/` : catalogue de tous les jeux, métadonnées officielles, découpages par
  patiente versionnés et vérifiés, échantillon d'images pour les tests et la démonstration.
- Contrôles obligatoires avant fusion (CI « CI OK ») ; la protection technique de `main` attend
  GitHub Pro (dépôt privé).

## Fait (9 octobre 2026)

- Notebook d'entraînement sur GPU gratuit (Kaggle, Colab) : test rapide réussi sur T4, premier
  entraînement complet de M1 et M2 lancé sur Kaggle.
- Cahier des charges v2.1 (Markdown + PDF) : entraînement sur GPU gratuit, chaîne de
  prétraitement et effectifs des découpages, gestion des secrets (ENF-13), nouveaux risques.

## Fait (2 décembre 2026)

- Jeux préparés par R1 sur le Drive branchés au dépôt : HC18 V2 (masques pleins, 12 quasi-doublons
  exclus), masques des structures cérébrales (cerveau, CSP, ventricules), ACOUSLIC-AI en 2D
  (300 cas, abdomen optimal et sous-optimal, contrôles des masques).
- Découpages de référence de l'équipe versionnés et lus par l'entraînement : HC18 (697 / 143 / 147
  images) et ACOUSLIC-AI (210 / 46 / 44 cas groupés par patiente). Les résultats du 9 octobre
  (ancien découpage HC18) sont à refaire.
- Entraînements prêts pour les structures cérébrales et l'abdomen (M3), export ONNX et notebook
  Kaggle/Colab correspondants.

| Priorité | Travail | Critère de fin |
| --- | --- | --- |
| P0 | Faire valider le cahier des charges v2.1 (J1) | Version 2.1 approuvée par l'encadrant ; rôles R1 à R5 attribués |
| P0 | Protéger `main` (GitHub Pro étudiant, ENF-12) | Pull request, CI « CI OK » et relecture exigées par GitHub avant toute fusion |
| P0 | Reproduire l'environnement et les tests synthétiques | Setup réussi sur chaque poste ; exécution d'entraînement, export ONNX et inférence documentée |
| P0 | Compléter l'audit des données (R1, ENF-06) | Licences « à vérifier » tranchées ; aucun doublon d'image entre train/validation/test (contrôle des images identiques) |
| P1 | Établir la baseline M1 (EF-03, EF-04) | Classification from scratch, F1 macro et matrice de confusion ; test externe africain et rejet des images douteuses évalués |
| P1 | Établir la baseline M2 (EF-05) | Segmentation from scratch ; Dice, distance de Hausdorff et erreurs PC/BIP en mm mesurés |
| P1 | Développer la biométrie abdominale M3 (EF-06) | Entraînement sur ACOUSLIC-AI 2D lancé ; choix d'image, segmentation et erreur PA en mm évalués sur le test |
| P1 | Compléter M4 (EF-07, EF-08) | Vérifier les calculs et ajouter les références INTERGROWTH-21st prévues ; la base actuelle utilise les percentiles Hadlock |
| P1 | Compléter la validation et l'audit M7 (OS5, ENF-04) | Validation/correction/rejet, rôles et journal horodaté testés ; version du modèle conservée |
| P1 | Compléter le prétraitement et le flux DICOM (EF-01, EF-02, ENF-09) | Anonymisation, calibration et échange Orthanc démontrés |
| P1 | Préparer M5 et l'explicabilité (EF-09, EF-12) | Mesures des ventricules, alertes et explications évaluées sur un jeu réservé au test |
| P2 | Évaluer la preuve de concept d'anomalies (EF-10) | Regroupement des augmentations par image d'origine et limites de provenance documentés |
| P2 | Évaluer M6, option premier trimestre (EF-11) | Architecture from scratch et métriques sur un jeu externe documentées |
| P1 | Finaliser la recette et le déploiement | Scénario tête + abdomen + rejet hors plan + validation + PDF ; Docker Compose vérifié |

## Jalons indicatifs du cahier des charges

- J1, fin S2 : cadrage et cahier des charges v2.1 validés.
- J2, fin S5 : baselines M1 et M2 mesurées.
- J3, fin S13 : modules essentiels intégrés et scénario de recette passé.
- J4, S16 : rapport, présentation et démonstration remis.

Les semaines sont relatives au début du projet ; aucune date calendaire n'est imposée.

## Références du dépôt

- [Cahier des charges v2.1](specifications/Cahier_des_charges_FetoVision_v2.md) ([PDF](specifications/Cahier_des_charges_FetoVision_v2.pdf))
- [Cahier des charges original (v1.0)](specifications/Cahier_des_charges_FetoVision.pdf)
- [Décision 0001 : from scratch](decisions/0001-from-scratch.md)
- [Décision 0002 : interface Streamlit](decisions/0002-interface-streamlit.md)
- [Catalogue des données](../data/README.md)
- [Guide de contribution](../CONTRIBUTING.md)
