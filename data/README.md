# Données

Ce dossier n'est pas versionné dans Git (voir `.gitignore`). Il se remplit avec :

```
python scripts/download_data.py          # ou double-clic sur download_data.bat
```

| Dossier | Contenu | Source | Licence |
|---|---|---|---|
| `raw/hc18/` | 999 images annotées (contour de la tête) + PC de référence | Zenodo 10.5281/zenodo.1327317 | CC BY 4.0 |
| `raw/fetal_planes_db/` | 12 400 images, 6 plans, découpage officiel train/test | Zenodo 10.5281/zenodo.3904280 | CC BY 4.0 |
| `raw/africa/` | environ 450 images de 5 pays africains (test externe) | Zenodo 10.5281/zenodo.7540448 | CC BY 4.0 |
| `raw/acouslic/` | balayages abdominaux ACOUSLIC-AI v1.1 (38 Go, à la demande) | Zenodo 10.5281/zenodo.12697994 | CC BY-NC-SA 4.0 |
| `processed/` | masques HC18 générés automatiquement | — | — |
| `nnunet/` | données au format nnU-Net (variables `nnUNet_raw`, etc.) | — | — |
| `fetovision.db` | base SQLite de l'application en local | — | — |

Règles d'équipe :

- citer chaque jeu utilisé dans le rapport (auteurs, DOI, licence) ;
- aucune image de patiente réelle hors de ces jeux publics sans anonymisation complète et
  accord écrit (loi 09-08, déclaration CNDP) ;
- pour partager un jeu transformé entre vous, utilisez DVC (`dvc add data/processed/...`).
