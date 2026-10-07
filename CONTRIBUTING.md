# Travailler sur FetoVision

## Récupérer le projet

Un accès au dépôt privé est nécessaire.

```bash
git clone https://github.com/Amineelmoumen/FetoVision.git
cd FetoVision
git switch -c feat/ma-fonctionnalite
```

La branche `main` contient la base commune. Chaque changement passe par une branche
`feat/...`, `fix/...` ou `docs/...`, puis une pull request vers `main`.

## Préparer l'environnement

Sous Windows, lancer `setup_windows.bat`. Le script installe Python 3.12, les dépendances
verrouillées et le frontend ; il peut télécharger plusieurs gigaoctets pour PyTorch.
Ouvrir ensuite `terminal_fetovision.bat` pour utiliser l'environnement activé.

Sous Linux ou macOS :

```bash
bash scripts/setup_unix.sh
source .venv/bin/activate
```

Le téléchargement des données est une étape distincte : `download_data.bat` sous Windows,
ou `python scripts/download_data.py`. Les tests synthétiques n'en ont pas besoin.
Voir le [README](README.md) pour lancer le backend, le frontend et les entraînements.

## Vérifier avant une pull request

Depuis la racine, dans l'environnement Python activé :

```bash
python -m pytest -q
```

Pour l'interface :

```bash
cd frontend
npm ci
npm run build
```

GitHub Actions exécute ces vérifications sur les pull requests et les commits de `main`.
Le test `test_guard_and_models.py` vérifie notamment le blocage des poids pré-entraînés.

## Règles d'entraînement

- Tous les modèles démarrent avec des poids aléatoires : `weights=None`,
  `pretrained=False`, architecture YOLO en `.yaml`.
- Les architectures existantes sont autorisées. Les poids ImageNet, les modèles de
  fondation pré-entraînés et les checkpoints tiers ne le sont pas.
- La reprise d'un checkpoint entraîné par l'équipe depuis une initialisation aléatoire
  est autorisée si sa provenance, sa configuration et ses données sont documentées.
- Conserver les graines, les configurations et les découpages par patiente.
- Consigner les expériences et métriques dans MLflow. Les poids et données restent
  hors Git ; leur stockage et leur éventuel suivi DVC se définissent séparément.

## Contenu des commits

Ne pas versionner les secrets, `.env`, bases locales, images de patientes, journaux,
environnements ou modèles entraînés. `.env.example` contient uniquement des exemples.
Vérifier `git status` et `git diff --cached` avant chaque commit.

Décrire dans la pull request le problème traité, le résultat et les vérifications
effectuées. Relier la tâche ou l'exigence concernée (par exemple `EF-05`).
Modifier les dépendances dans `requirements/*.in`, régénérer les fichiers de verrouillage
suivant leurs instructions et conserver `frontend/package-lock.json` à jour.

Les rôles et accès des membres de l'équipe seront attribués par le propriétaire du dépôt.
