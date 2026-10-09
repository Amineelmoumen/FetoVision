# Données de FetoVision

Ce dossier rassemble **toutes les données du projet** : le catalogue des jeux utilisés ou
prévus, les métadonnées officielles, les découpages par patiente et un petit échantillon
d'images. Les jeux complets (2,3 Go) restent hors de Git et se téléchargent en une commande.

```
python scripts/download_data.py            # ou double-clic sur download_data.bat
python scripts/download_data.py --list     # tous les jeux du catalogue et leur statut
```

## Ce qui est versionné dans Git

| Chemin | Contenu | Produit par |
|---|---|---|
| `catalog.yaml` | Catalogue : source, DOI, licence, fichiers et MD5, modules du cahier des charges | à la main (revue en pull request) |
| `MANIFEST.csv` | Chaque fichier ci-dessous : jeu d'origine, chemin dans l'archive, licence, MD5, taille | `scripts/build_data_sample.py` |
| `metadata/<jeu>/` | Fichiers officiels de métadonnées, recopiés tels quels (taille du pixel, PC de référence, plan, patiente, découpage officiel) | `scripts/build_data_sample.py` |
| `splits/<jeu>.csv` | Découpage train / val / test **par patiente** (graine 42), calculé par le code d'entraînement (`fetovision_ai.data.splits`) | `scripts/build_data_sample.py` |
| `sample/<jeu>/` | Échantillon pour les tests et la démonstration (CC BY 4.0) : 4 coupes de tête HC18 avec leur annotation, une image par plan de FETAL_PLANES_DB et du jeu africain, toutes prises hors entraînement | `scripts/build_data_sample.py` |

Les fichiers produits ne se modifient pas à la main : la CI compare chaque fichier à son MD5
dans `MANIFEST.csv` et refuse tout fichier inconnu. Pour les régénérer (après une modification
du catalogue ou du code de découpage), lancez `python scripts/build_data_sample.py` ou le
workflow GitHub **Données** (onglet Actions, sur votre branche) : il ne télécharge que les
morceaux utiles des archives et committe le résultat sur la branche.

`ai/tests/test_data_splits.py` vérifie que le code d'entraînement produit toujours les
découpages versionnés : impossible de changer de découpage sans le voir dans la revue.

## Catalogue des jeux

### Utilisés (téléchargés par défaut, 2,3 Go)

| Jeu | Contenu | Module | Licence | Source |
|---|---|---|---|---|
| HC18 | 999 images annotées (contour de la tête) + 335 de test, taille du pixel, PC de référence | M2, M4 | CC BY 4.0 | [10.5281/zenodo.1327317](https://doi.org/10.5281/zenodo.1327317) |
| FETAL_PLANES_DB | 12 400 images, 6 plans (dont 3 sous-plans cérébraux), découpage officiel par patiente | M1 | CC BY 4.0 | [10.5281/zenodo.3904280](https://doi.org/10.5281/zenodo.3904280) |
| Plans fœtaux africains | environ 450 images, 4 plans, 5 pays (test externe de généralisation) | M1 | CC BY 4.0 | [10.5281/zenodo.7540448](https://doi.org/10.5281/zenodo.7540448) |

### À la demande

| Jeu | Contenu | Module | Licence | Source |
|---|---|---|---|---|
| ACOUSLIC-AI v1.1 | 300 balayages abdominaux (Sierra Leone), masques et PA de référence, 38 Go : `python scripts/download_data.py acouslic` | M3 | CC BY-NC-SA 4.0 | [10.5281/zenodo.12697994](https://doi.org/10.5281/zenodo.12697994) |

### Prévus (fichiers et MD5 à ajouter au catalogue avant usage)

| Jeu | Usage | Module | Licence | Source |
|---|---|---|---|---|
| Large Fetal Head Biometry | cerveau, cavum du septum pellucidum, ventricules latéraux (3 832 images) | M2, M5 | CC BY 4.0 | [10.5281/zenodo.8265464](https://doi.org/10.5281/zenodo.8265464) |
| Dataset for Fetus Framework | plan sagittal du premier trimestre, clarté nucale (option) | M6 | CC BY 4.0 | [Mendeley](https://data.mendeley.com/datasets/n2rbrb9t4f/1) |
| FASS | contrôle qualité du plan abdominal | M3 | à vérifier | [10.17632/4gcpm9dsc3.1](https://doi.org/10.17632/4gcpm9dsc3.1) |
| Fetal Planes & Organs | plans supplémentaires (11 plans, Roumanie) | M1 | à vérifier | [10.5281/zenodo.14093338](https://doi.org/10.5281/zenodo.14093338) |
| PSFHS | angle de progression pendant le travail (extension) | extension | à vérifier | [10.5281/zenodo.10969427](https://doi.org/10.5281/zenodo.10969427) |
| FOCUS | rapport cardiothoracique (extension) | extension | à vérifier | [10.5281/zenodo.14597550](https://doi.org/10.5281/zenodo.14597550) |
| Roboflow fetal-brain | preuve de concept d'anomalies cérébrales ; images déjà augmentées à regrouper par image d'origine | M5 | CC BY 4.0 | [Roboflow Universe](https://universe.roboflow.com/computer-vision-m75wg/object-detection-oitdc) |

### Écarté

| Jeu | Raison | Source |
|---|---|---|
| Ultrasound Fetus Dataset | trop peu documenté pour servir de base | [Mendeley](https://data.mendeley.com/datasets/yrzzw9m6kk/2) |

Les licences « à vérifier » doivent être relues sur la page du jeu avant tout usage.

## Dossiers locaux (jamais dans Git)

| Dossier | Contenu |
|---|---|
| `raw/<jeu>/` | jeux complets téléchargés par `scripts/download_data.py` |
| `downloads/` | archives en cours de téléchargement (reprise automatique) |
| `processed/` | masques HC18 générés automatiquement |
| `nnunet/` | données au format nnU-Net (variables `nnUNet_raw`, etc.) |
| `fetovision.db` | base SQLite de l'application en local |

## Règles d'équipe

- Citer chaque jeu utilisé dans le rapport (auteurs, DOI, licence) ; les références sont dans
  `catalog.yaml`. L'échantillon de `sample/` est redistribué selon la licence CC BY 4.0 de
  chaque jeu, avec son attribution dans `MANIFEST.csv`.
- Aucune image de patiente réelle hors de ces jeux publics sans anonymisation complète et
  accord écrit (loi 09-08, déclaration CNDP) ; la CI refuse les images hors de `sample/`.
- Ajouter un jeu : le décrire dans `catalog.yaml` et dans ce tableau (même pull request).
- Pour partager un jeu transformé entre vous, utilisez DVC (`dvc add data/processed/...`).
