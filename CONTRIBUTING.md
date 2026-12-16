# Travailler sur FetoVision

## Récupérer le projet

Un accès au dépôt privé est nécessaire.

```bash
git clone https://github.com/Amineelmoumen/FetoVision.git
cd FetoVision
git switch -c feat/ma-fonctionnalite
```

La branche `main` contient la base commune et elle est **protégée** : personne n'y pousse
directement. Chaque changement passe par une branche `feat/...`, `fix/...` ou `docs/...`, puis
une pull request vers `main`.

## Préparer l'environnement

Sous Windows, lancer `setup_windows.bat`. Le script installe Python 3.12 et les dépendances
verrouillées (IA, API FastAPI, interface Streamlit) ; il peut télécharger plusieurs gigaoctets
pour PyTorch. Ouvrir ensuite `terminal_fetovision.bat` pour utiliser l'environnement activé.

Sous Linux ou macOS :

```bash
bash scripts/setup_unix.sh
source .venv/bin/activate
```

Le téléchargement des jeux complets est une étape distincte : `download_data.bat` sous Windows,
ou `python scripts/download_data.py`, puis `python scripts/download_data.py --prepares` pour les
jeux préparés par l'équipe (HC18 V2, structures cérébrales, ACOUSLIC-AI en 2D, sur le Drive
partagé). Les tests n'en ont pas besoin (données synthétiques et échantillon versionné dans
`data/sample`).

**Données préparées (R1)** : une nouvelle version sur le Drive se déclare dans une pull request
qui met à jour `data/catalog.yaml` (section `prepared` : identifiant du fichier, taille, version)
et, si le découpage change, `data/splits/`. Le workflow **Données** régénère alors l'échantillon de
démonstration ; un découpage modifié rend les résultats précédents non comparables. Voir le [README](README.md) pour lancer l'API,
l'interface et les entraînements.

## Fusionner dans `main`

Une pull request ne peut être fusionnée que si :

1. un autre membre l'a **relue et approuvée** (une approbation ; un nouveau commit l'annule) ;
2. la vérification **CI OK** est verte : elle échoue dès qu'un des contrôles ci-dessous échoue ;
3. toutes les conversations de revue sont résolues.

Fusionner avec **Squash and merge** : un commit propre par pull request dans `main`.

| Contrôle (job GitHub Actions) | Ce qu'il vérifie | Corriger en local |
|---|---|---|
| Lint (Ruff) | Erreurs Python courantes : noms indéfinis, imports inutiles, pièges classiques, appels bloquants dans l'API | `ruff check .` (souvent `ruff check --fix .`) |
| Règles FetoVision | Aucun poids pré-entraîné (code, notebooks, configurations) ; ni poids, ni images médicales hors `data/sample`, ni base locale, ni secret, ni archive dans Git ; notebooks sans sorties ; `data/` conforme à `data/MANIFEST.csv` ; verrous à jour | `python -m pytest tests/test_project_rules.py -q` : chaque échec indique la correction |
| Tests Python (IA, API, interface) | Tous les tests, dont l'entraînement synthétique de bout en bout, l'API, les pages Streamlit contre la vraie API, les découpages par patiente et la biométrie sur l'échantillon réel | `python -m pytest -q` |
| Secrets (Gitleaks) | Aucun mot de passe, jeton ou clé dans les commits de la pull request | `gitleaks git --config .gitleaks.toml .` ; un secret poussé doit être **révoqué**, pas seulement effacé |
| Sécurité du code (Bandit) | Analyse statique de sécurité du code Python (sévérité moyenne ou haute) | `bandit -c pyproject.toml -r core ai/src backend/app frontend scripts --severity-level medium` |
| Images Docker et démo | Construction des images, démarrage de PostgreSQL + API + interface, parcours de démonstration (patiente, examen, courbe, PDF, analyse) | `docker compose up -d --build --wait` puis `python scripts/smoke_test_stack.py` |

Les pull requests qui ne touchent que la documentation sautent les tests longs. Un audit des
vulnérabilités des dépendances (`pip-audit`) tourne aussi chaque semaine.

## Règles d'entraînement

- Tous les modèles démarrent avec des poids aléatoires : `weights=None`,
  `pretrained=False`, architecture YOLO en `.yaml`.
- Les architectures existantes sont autorisées. Les poids ImageNet, les modèles de
  fondation pré-entraînés et les checkpoints tiers ne le sont pas.
- La reprise d'un checkpoint entraîné par l'équipe depuis une initialisation aléatoire
  est autorisée si sa provenance, sa configuration et ses données sont documentées.
- Conserver les graines, les configurations et les découpages par patiente (`data/splits/`).
- Consigner les expériences et métriques dans MLflow. Les poids et les jeux complets restent
  hors Git ; les modèles exportés (`models/onnx`) se partagent par DVC ou l'espace de l'équipe.

## Entraîner sur un GPU gratuit (Kaggle ou Colab)

Sans GPU NVIDIA, le notebook `ai/notebooks/02_entrainement_gpu_colab_kaggle.ipynb` lance les
mêmes scripts sur un GPU gratuit. Il clone le dépôt avec un jeton GitHub rangé dans le secret
`GITHUB_TOKEN` du notebook :

- propriétaire du dépôt : jeton *fine-grained* limité à `FetoVision`, *Contents* en lecture seule ;
- contributeur : jeton *classic*, portée `repo`, expiration courte (GitHub refuse les jetons
  *fine-grained* sur le dépôt d'un autre compte).

Un jeton ne se colle jamais dans un message, un fichier ou une cellule : uniquement dans les
secrets Kaggle ou Colab. Un jeton exposé se révoque aussitôt. Les étapes complètes sont dans
l'introduction du notebook.

## Données

- Le catalogue `data/catalog.yaml` décrit tous les jeux ; `data/README.md` en est la version
  lisible. Ajouter un jeu : mettre à jour les deux dans la même pull request.
- `data/metadata`, `data/splits`, `data/sample` et `data/MANIFEST.csv` sont produits par
  `python scripts/build_data_sample.py`, jamais modifiés à la main. Sur une branche, le workflow
  **Données** (onglet Actions) les régénère et les committe quand le catalogue, le script ou le
  code de découpage changent.
- Changer de découpage (graine, fractions) se justifie dans la pull request : la CI compare le
  découpage calculé par le code à celui versionné.

## Contenu des commits

Ne pas versionner les secrets, `.env`, bases locales, images de patientes, journaux,
environnements ou modèles entraînés. `.env.example` contient uniquement des exemples.
Vérifier `git status` et `git diff --cached` avant chaque commit.

Décrire dans la pull request le problème traité, le résultat et les vérifications
effectuées. Relier la tâche ou l'exigence concernée (par exemple `EF-05`).
Modifier les dépendances dans `requirements/*.in`, puis régénérer tous les verrous avec
`python scripts/update_locks.py` (développement Linux et Windows, images Docker) et committer
le tout ensemble.

Les rôles et accès des membres de l'équipe sont attribués par le propriétaire du dépôt.
