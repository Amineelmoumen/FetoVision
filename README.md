# FetoVision

Suivi de grossesse par vision artificielle sur échographies : identification du plan
échographique, segmentation de la tête fœtale, biométrie (PC, BIP, DFO), estimation du poids
fœtal (Hadlock) et courbe de croissance par percentiles.

Projet Capstone de 5e année, EMSI Marrakech (IIR, option IA & Data).

**Dépôt privé :** [Amineelmoumen/FetoVision](https://github.com/Amineelmoumen/FetoVision).
Pour travailler en équipe, consultez le [guide de contribution](CONTRIBUTING.md), la
[feuille de route](docs/ROADMAP.md) et la [décision from scratch](docs/decisions/0001-from-scratch.md).
Le [cahier des charges original](docs/specifications/Cahier_des_charges_FetoVision.pdf)
est conservé comme référence ; ses propositions de pré-entraînement sont remplacées par
la décision explicite du porteur de projet : tous les poids sont initialisés aléatoirement.

> **Règle du projet : aucun modèle pré-entraîné.** Les architectures connues (U-Net, ResNet,
> EfficientNet, nnU-Net…) sont autorisées, mais leurs poids sont initialisés aléatoirement et
> entraînés uniquement sur nos données. `fetovision_ai.guard` bloque tout téléchargement de poids
> et un test vérifie que ce blocage fonctionne.

> **Aide à la décision uniquement.** FetoVision ne pose pas de diagnostic : toute mesure et toute
> interprétation doivent être validées par un médecin.

## Démarrage rapide (Windows)

1. Double-cliquez sur **`setup_windows.bat`** (10 à 40 minutes : PyTorch CUDA pèse environ 3 Go).
   Aucun droit administrateur n'est nécessaire. Le script détecte le GPU NVIDIA et choisit la
   bonne version de PyTorch ; sans GPU, il installe la version CPU.
2. Double-cliquez sur **`download_data.bat`** pour récupérer les jeux publics (environ 2,3 Go).
3. Double-cliquez sur **`start_all.bat`** : l'API et l'interface s'ouvrent dans le navigateur.

Autres raccourcis : `terminal_fetovision.bat` (terminal avec l'environnement activé),
`start_tools.bat` (JupyterLab + MLflow). Rapport de vérification : `logs/check_env.txt`.

## Linux / macOS

```bash
bash scripts/setup_unix.sh            # options : --cpu --skip-frontend --with-data
source .venv/bin/activate
python scripts/download_data.py
uvicorn app.main:app --reload --app-dir backend     # API  : http://127.0.0.1:8000/docs
cd frontend && npm run dev                          # Web  : http://localhost:5173
```

## Ce qui est installé

| Couche | Outils |
|---|---|
| Python | 3.12 géré par [uv](https://docs.astral.sh/uv/), environnement `.venv`, versions verrouillées (`requirements/lock-*.txt`) |
| Deep learning | PyTorch (CUDA ou CPU), torchvision, MONAI, nnU-Net v2, torchmetrics, grad-cam |
| Vision et données | OpenCV, scikit-image, pandas, scikit-learn, pydicom, SimpleITK |
| Export | ONNX + onnxscript, ONNX Runtime (inférence sans PyTorch) |
| Expériences | MLflow (base SQLite locale `mlruns/`), DVC, JupyterLab |
| Backend | FastAPI, SQLAlchemy 2 (SQLite en local, PostgreSQL avec Docker), JWT, ReportLab (PDF) |
| Frontend | React 19, Vite 8, TypeScript, Tailwind CSS 4, Recharts |
| DevOps | Git, GitHub Actions (`.github/workflows/ci.yml`), Docker Compose |

## Données

`python scripts/download_data.py` télécharge depuis Zenodo, vérifie les sommes MD5 et reprend
un téléchargement interrompu. Détail et licences : [`data/README.md`](data/README.md).

| Jeu | Rôle dans le projet | Taille |
|---|---|---|
| HC18 | segmentation de la tête + PC de référence | 177 Mo |
| FETAL_PLANES_DB | classification des 6 plans | 2,1 Go |
| Afrique (5 pays) | test de généralisation sur échographes modestes | 43 Mo |
| ACOUSLIC-AI v1.1 | périmètre abdominal (à la demande : `download_data.py acouslic`) | 38 Go |

## Entraîner les modèles

Depuis `terminal_fetovision.bat` (ou avec `.venv` activé), à la racine du repo :

```bash
# Test rapide de la machine, sans données (1 à 2 minutes)
python -m fetovision_ai.train_segmentation data.source=synthetic train.epochs=2
python -m fetovision_ai.train_classifier data.source=synthetic train.epochs=2

# Segmentation de la tête (HC18) : Dice + erreur sur le PC en mm
python -m fetovision_ai.train_segmentation
python -m fetovision_ai.train_segmentation model.name=attention_unet train.epochs=150

# Classification des plans (FETAL_PLANES_DB, test externe sur le jeu africain)
python -m fetovision_ai.train_classifier
python -m fetovision_ai.train_classifier model.name=efficientnet_b0 train.batch_size=32

# Export pour l'application (puis « Recharger les modèles » dans l'interface)
python -m fetovision_ai.export_onnx models/hc18/<run>/best.pt
python -m fetovision_ai.export_onnx models/planes/<run>/best.pt

# Analyse d'une image en ligne de commande
python -m fetovision_ai.infer image.png --pixel-size 0.12 --overlay resultat.png
```

Les paramètres sont dans `ai/configs/*.yaml` et se surchargent en ligne de commande
(`cle.sous_cle=valeur`). Chaque entraînement écrit `best.pt`, l'historique, les résultats et les
matrices de confusion dans `models/<tâche>/<modèle>-<date>/`, et les suit dans MLflow
(`start_tools.bat`, puis http://127.0.0.1:5000).

**nnU-Net (référence forte, from scratch)** :

```bash
python scripts/nnunet_prepare_hc18.py          # mêmes patientes de test que notre U-Net
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 2d 0                        # puis folds 1 à 4
```

Les découpages train / validation / test sont groupés par patiente partout (pas de fuite de
données entre images d'une même grossesse).

## Lancer l'application

| Composant | Commande | Adresse |
|---|---|---|
| API | `start_backend.bat` | http://127.0.0.1:8000/docs |
| Interface | `start_frontend.bat` | http://localhost:5173 |
| Tout en Docker | `docker compose up --build` | http://localhost:8080 |

L'interface permet de créer des patientes (code pseudonyme uniquement), de saisir les mesures
d'un examen, de suivre l'estimation du poids fœtal sur les percentiles de Hadlock, d'éditer un
compte rendu PDF et d'analyser une échographie (PNG, JPG ou DICOM) avec les modèles exportés.

Authentification des médecins : `AUTH_ENABLED=true` dans `.env`.

## Organisation du dépôt

```
FetoVision/
├── ai/
│   ├── configs/            hyperparamètres (YAML)
│   ├── notebooks/          exploration
│   ├── src/fetovision_ai/  données, modèles (from scratch), entraînement, export ONNX
│   └── tests/
├── core/fetovision_core/   biométrie, formules cliniques, inférence ONNX (partagé IA + backend)
├── backend/app/            API FastAPI : patientes, examens, analyse, rapports PDF
├── frontend/src/           interface React
├── scripts/                setup, téléchargement des données, nnU-Net, vérification
├── requirements/           dépendances (.in) et versions verrouillées (lock-*.txt)
├── data/  models/          non versionnés (voir leurs README)
└── docker-compose.yml
```

| Rôle | Dossiers principaux |
|---|---|
| IA 1 : classification des plans | `ai/src/fetovision_ai/train_classifier.py`, `data/planes.py`, `models/classifiers.py` |
| IA 2 : segmentation et biométrie | `ai/src/fetovision_ai/train_segmentation.py`, `models/unet.py`, `core/fetovision_core/biometry.py`, nnU-Net |
| Data et MLOps | `scripts/`, DVC, MLflow, `export_onnx.py`, Docker, CI |
| Backend | `backend/app/`, `core/fetovision_core/clinical.py` |
| Frontend | `frontend/src/` |

## Règles d'équipe

- Une branche par fonctionnalité (`feat/segmentation-attention`, `fix/upload-dicom`…), fusion par
  pull request : la CI lance les tests et le build de l'interface.
- Lancer `python -m pytest -q` avant chaque pull request.
- Jamais de poids pré-entraînés, jamais de données de patientes réelles dans Git.
- Toute image clinique réelle doit être anonymisée ; son usage suppose un accord écrit et une
  déclaration à la CNDP (loi 09-08).
- Modifier une dépendance : éditer `requirements/*.in`, régénérer les `lock-*.txt` (commande en
  tête du fichier) et le signaler à l'équipe.

## Dépannage

| Problème | Solution |
|---|---|
| Le GPU n'est pas utilisé | Mettre à jour le pilote NVIDIA, puis relancer `setup_windows.bat` |
| Mémoire GPU insuffisante | Réduire `train.batch_size`, ou `data.height=192 data.width=288` pour HC18 |
| `nnUNet_raw` non défini | Ouvrir un nouveau terminal après le setup (variables utilisateur Windows) |
| L'interface affiche « API injoignable » | Lancer `start_backend.bat` |
| Analyse : « Aucun modèle ONNX » | Entraîner, exporter, puis cliquer sur « Recharger les modèles » |
| Repartir de zéro | Supprimer `.venv` puis relancer `setup_windows.bat` |
