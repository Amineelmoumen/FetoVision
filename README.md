# FetoVision

Suivi de grossesse par vision artificielle sur échographies : identification du plan
échographique, segmentation de la tête fœtale, biométrie (PC, BIP, DFO), estimation du poids
fœtal (Hadlock) et courbe de croissance par percentiles. API **FastAPI**, interface praticien
**Streamlit**, modèles entraînés **from scratch** et servis en ONNX.

Projet Capstone de 5e année, EMSI Marrakech (IIR, option IA & Data).

**Dépôt privé :** [Amineelmoumen/FetoVision](https://github.com/Amineelmoumen/FetoVision).
Pour travailler en équipe : [guide de contribution](CONTRIBUTING.md) (pull requests et
contrôles obligatoires), [feuille de route](docs/ROADMAP.md),
[cahier des charges v2.1](docs/specifications/Cahier_des_charges_FetoVision_v2.md)
([PDF](docs/specifications/Cahier_des_charges_FetoVision_v2.pdf)) et décisions
[0001 from scratch](docs/decisions/0001-from-scratch.md) et
[0002 Streamlit](docs/decisions/0002-interface-streamlit.md). Le
[cahier des charges original](docs/specifications/Cahier_des_charges_FetoVision.pdf) (v1.0)
est conservé tel quel.

> **Règle du projet : aucun modèle pré-entraîné.** Les architectures connues (U-Net, ResNet,
> EfficientNet, nnU-Net…) sont autorisées, mais leurs poids sont initialisés aléatoirement et
> entraînés uniquement sur nos données. `fetovision_ai.guard` bloque tout téléchargement de poids
> et la CI refuse tout code ou configuration qui en chargerait.

> **Aide à la décision uniquement.** FetoVision ne pose pas de diagnostic : toute mesure et toute
> interprétation doivent être validées par un médecin.

## Démarrage rapide (Windows)

1. Double-cliquez sur **`setup_windows.bat`** (10 à 40 minutes : PyTorch CUDA pèse environ 3 Go).
   Aucun droit administrateur n'est nécessaire. Le script détecte le GPU NVIDIA et choisit la
   bonne version de PyTorch ; sans GPU, il installe la version CPU. Tout est en Python : pas de
   Node.js à installer.
2. Double-cliquez sur **`start_all.bat`** : l'API et l'interface s'ouvrent dans le navigateur
   (http://localhost:8501). Des images de démonstration sont déjà dans `data/sample`.
3. Pour entraîner les modèles, double-cliquez sur **`download_data.bat`** (jeux publics complets,
   environ 2,3 Go), puis lancez `python scripts/download_data.py --prepares` dans
   `terminal_fetovision.bat` (jeux préparés par l'équipe sur le Drive, environ 1,9 Go).

Autres raccourcis : `terminal_fetovision.bat` (terminal avec l'environnement activé),
`start_tools.bat` (JupyterLab + MLflow). Rapport de vérification : `logs/check_env.txt`.

## Linux / macOS

```bash
bash scripts/setup_unix.sh                          # options : --cpu --with-data
source .venv/bin/activate
uvicorn app.main:app --reload --app-dir backend     # API : http://127.0.0.1:8000/docs
(cd frontend && streamlit run streamlit_app.py)     # interface : http://localhost:8501
python scripts/download_data.py                     # jeux complets, pour l'entraînement
python scripts/download_data.py --prepares          # jeux préparés par l'équipe (Drive)
```

Toutes les commandes se lancent depuis la racine du repo. L'API et l'interface restent au premier
plan : ouvrez un terminal pour chacune et activez `.venv` dans chaque terminal.

## Ce qui est installé

| Couche | Outils |
|---|---|
| Python | 3.12 géré par [uv](https://docs.astral.sh/uv/), environnement `.venv`, versions verrouillées (`requirements/lock-*.txt`) |
| Deep learning | PyTorch (CUDA ou CPU), torchvision, MONAI, nnU-Net v2, Ultralytics (YOLO), torchmetrics, grad-cam |
| Vision et données | OpenCV, scikit-image, pandas, scikit-learn, pydicom, SimpleITK |
| Export | ONNX + onnxscript, ONNX Runtime (inférence sans PyTorch) |
| Expériences | MLflow (base SQLite locale `mlruns/`), DVC, JupyterLab |
| API | FastAPI, SQLAlchemy 2 (SQLite en local, PostgreSQL avec Docker), JWT, ReportLab (PDF) |
| Interface | Streamlit, Altair (courbes), httpx (client de l'API) |
| Qualité | GitHub Actions : Ruff, Pytest (dont AppTest Streamlit), Gitleaks, Bandit, pip-audit, Docker Compose |

## Données

Le dossier [`data/`](data/README.md) rassemble toutes les données du projet :

| Élément | Contenu |
|---|---|
| `data/catalog.yaml` | Catalogue de tous les jeux : source, DOI, licence, fichiers et MD5, modules du cahier des charges |
| `data/metadata/` | Métadonnées officielles (taille du pixel, PC de référence, plans, patientes) |
| `data/splits/` | Découpages train / val / test **par patiente**, lus par l'entraînement (HC18 et ACOUSLIC-AI : référence de l'équipe) |
| `data/sample/` | Échantillon d'images (CC BY 4.0) pour les tests et la démonstration |
| `data/MANIFEST.csv` | Origine, licence et MD5 de chaque fichier versionné |

`python scripts/download_data.py` télécharge les jeux complets depuis Zenodo dans `data/raw/`,
vérifie les sommes MD5 et reprend un téléchargement interrompu. `--prepares` ajoute les jeux
préparés par l'équipe (Google Drive partagé) : ce sont eux qu'utilisent les entraînements de
segmentation. `python scripts/check_prepared_data.py` les contrôle avant d'entraîner.

| Jeu | Rôle dans le projet | Taille |
|---|---|---|
| HC18 V2 (préparé) | segmentation de la tête + PC de référence (`hc18_v2`) | 133 Mo |
| Structures sur HC18 (préparé) | cerveau, CSP, ventricules (`hc18_structures`) | 3 Mo |
| ACOUSLIC-AI 2D (préparé) | abdomen fœtal et périmètre abdominal (`acouslic_2d`) | 1,8 Go |
| FETAL_PLANES_DB | classification des 6 plans | 2,1 Go |
| Afrique (5 pays) | test de généralisation sur échographes modestes | 43 Mo |
| HC18, ACOUSLIC-AI v1.1 | jeux publics d'origine (`download_data.py hc18`, `acouslic` à la demande, 38 Go) | 177 Mo, 38 Go |

## Entraîner les modèles

Depuis `terminal_fetovision.bat` (ou avec `.venv` activé), à la racine du repo :

```bash
# Test rapide de la machine, sans données (1 à 2 minutes)
python -m fetovision_ai.train_segmentation data.source=synthetic train.epochs=2
python -m fetovision_ai.train_classifier data.source=synthetic train.epochs=2

# Segmentation de la tête (HC18 V2) : Dice + erreur sur le PC en mm
python -m fetovision_ai.train_segmentation
python -m fetovision_ai.train_segmentation model.name=attention_unet train.epochs=150

# Structures cérébrales (cerveau, CSP, ventricules) : Dice par structure
python -m fetovision_ai.train_segmentation --config ai/configs/hc18_structures.yaml

# Abdomen (ACOUSLIC-AI 2D, M3) : Dice, coupe optimale reconnue, erreur sur le PA en mm
python -m fetovision_ai.train_segmentation --config ai/configs/acouslic_segmentation.yaml

# Classification des plans (FETAL_PLANES_DB, test externe sur le jeu africain)
python -m fetovision_ai.train_classifier
python -m fetovision_ai.train_classifier model.name=efficientnet_b0 train.batch_size=32

# Export pour l'application (puis « Recharger les modèles » dans l'interface)
python -m fetovision_ai.export_onnx models/hc18/<run>/best.pt              # hc18_unet.onnx
python -m fetovision_ai.export_onnx models/hc18_structures/<run>/best.pt   # structures_unet.onnx
python -m fetovision_ai.export_onnx models/acouslic/<run>/best.pt          # abdomen_unet.onnx
python -m fetovision_ai.export_onnx models/planes/<run>/best.pt            # planes.onnx

# Analyse d'une image en ligne de commande
python -m fetovision_ai.infer image.png --pixel-size 0.12 --overlay resultat.png
```

Les paramètres sont dans `ai/configs/*.yaml` et se surchargent en ligne de commande
(`cle.sous_cle=valeur`). Chaque entraînement écrit `best.pt`, l'historique, les résultats et les
matrices de confusion dans `models/<tâche>/<modèle>-<date>/`, et les suit dans MLflow
(`start_tools.bat`, puis http://127.0.0.1:5000).

**Sans GPU NVIDIA** : `ai/notebooks/02_entrainement_gpu_colab_kaggle.ipynb` lance les mêmes
entraînements sur le GPU gratuit de Google Colab ou de Kaggle (mode d'emploi en tête du notebook),
puis on exporte en ONNX en local.

**nnU-Net (référence forte, from scratch)** :

```bash
python scripts/nnunet_prepare_hc18.py          # même partie test que notre U-Net
nnUNetv2_plan_and_preprocess -d 501 --verify_dataset_integrity
nnUNetv2_train 501 2d 0                        # puis folds 1 à 4
```

**Détection YOLO (M5 et M6, from scratch)** : structures cérébrales et anomalies (M5), structures
du plan sagittal du premier trimestre (M6). Le réseau est construit depuis un fichier
d'architecture `.yaml`, jamais depuis des poids `.pt`.

```bash
python -m fetovision_ai.train_detection data.source=synthetic train.epochs=2  # test rapide
python -m fetovision_ai.train_detection data.yaml=chemin/vers/data.yaml       # jeu au format Ultralytics
python -m fetovision_ai.train_detection model.arch=yolo26s.yaml train.epochs=200
```

Le jeu se fournit au format Ultralytics (défaut : `data/processed/yolo/data.yaml`) ; les jeux
prévus pour M5 et M6 sont listés dans [`data/README.md`](data/README.md). Les poids sont écrits
dans `models/detection/<architecture>-<date>/weights/best.pt` et l'entraînement est suivi dans
MLflow. `export_onnx` ne traite pas encore la détection et l'API ne la sert pas. Ultralytics est
sous licence AGPL-3.0 : usage académique sans restriction, mais une diffusion du logiciel
imposerait de publier son code source.

Les découpages train / validation / test sont groupés par patiente partout (pas de fuite de
données entre images d'une même grossesse) et versionnés dans `data/splits/`.

## Lancer l'application

| Composant | Commande | Adresse |
|---|---|---|
| API | `start_backend.bat` | http://127.0.0.1:8000/docs |
| Interface Streamlit | `start_frontend.bat` | http://localhost:8501 |
| Les deux | `start_all.bat` | http://localhost:8501 |
| Tout en Docker (PostgreSQL + API + interface) | `docker compose up --build` | http://localhost:8501 |

| Avec l'automatisation n8n | `docker compose --profile automation up --build` | http://localhost:5678 |

L'interface ne fait aucun calcul clinique : tout passe par l'API (`FETOVISION_API_URL`, défaut
http://127.0.0.1:8000). Deux thèmes : **sombre** « salle d'échographie » (par défaut) et **clair**
« papier clinique », au choix dans la barre latérale et mémorisés par le navigateur. Police
Atkinson Hyperlegible (chiffres faciles à distinguer), servie par l'interface elle-même.

| Écran | Ce qu'on y fait |
|---|---|
| Poste de travail | Ce qui attend une décision : mesures de l'IA à valider (« Tout valider »), alertes de croissance, échographies T1/T2/T3 à programmer ; raccourcis |
| Patientes | Liste avec terme, trimestre, dernier EPF, croissance, mesures à valider ; recherche (côté API) et filtres ; création d'un dossier (code pseudonyme uniquement) |
| Dossier patiente | Frise de la grossesse (trimestres, échographies recommandées, examens), courbe de croissance Plotly (percentiles de Hadlock), examens en lectures d'étrier : **valider, corriger ou rejeter** chaque mesure de l'IA ; modification du dossier et des examens, compte rendu PDF |
| Analyser une échographie | L'écran de l'échographe : image et calques (contour, structures), plan reconnu et sa confiance, temps de calcul par étape, mesures (PC, BIP, DFO, PA) ; ajout au suivi, mesures « à valider » |
| Tableau de bord | Requêtes et erreurs par jour, temps de réponse par route (p50, p95), plans reconnus, décisions des médecins sur l'IA (taux d'acceptation, écart des corrections), durée d'une analyse par étape, scores des modèles |
| Modèles et données | Modèles chargés (module, architecture, date d'export, score de validation), jeux de données et découpages par patiente |
| Automatisations (admin) | État du webhook n8n, schéma des deux workflows, test d'envoi, derniers événements |
| Comptes et audit (admin) | Rôles et activation des comptes, journal d'audit de chaque action |

### Comptes et rôles

`AUTH_ENABLED=false` (défaut, poste de développement) : pas de connexion, le poste local a tous
les droits. Avec `AUTH_ENABLED=true` : connexion par e-mail et mot de passe (jeton JWT), deux rôles.

| Rôle | Peut |
|---|---|
| `medecin` | consulter, créer et modifier dossiers et examens, valider, corriger ou rejeter les mesures de l'IA |
| `admin` | tout, plus : suppressions, rechargement des modèles, comptes et journal d'audit, test de l'automatisation |

Une inscription crée toujours un compte `medecin`. Le premier administrateur se crée en ligne de
commande (mot de passe demandé sans écho), les suivants depuis l'écran « Comptes et audit » :

```bash
python scripts/create_admin.py --email admin@cabinet.ma --name "Dr Admin"
python scripts/create_admin.py --email dr@cabinet.ma --promote   # compte existant -> admin
```

### Notions du cours appliquées

| Séance du cours | Dans FetoVision |
|---|---|
| 1. Architecture, observabilité | Interface, API, base, IA et automatisation séparées ; temps de chaque requête (en-tête `X-Process-Time-Ms`), journal par route, `GET /api/stats` et écran Tableau de bord |
| 2-3. FastAPI | Routes par domaine (`APIRouter`), schémas Pydantic d'entrée et de sortie (`response_model`), codes 201/204/401/403/404/409/422/503, dépendances (`Depends` : session, compte, rôle, pagination), modèles chargés au démarrage, documentation `/docs` |
| 4. Base de données | SQLAlchemy 2, CRUD complet (POST, GET, PUT, PATCH, DELETE), 409 sur doublon, `rollback`, mise à niveau des bases existantes au démarrage |
| 5. Streamlit | Navigation par sections, thèmes, formulaires et fenêtres (`st.dialog`), tableaux interactifs, graphiques Plotly, appels de l'API avec délai et gestion d'erreur |
| 6. Authentification | Argon2, JWT (`sub`, `role`, `iat`, `exp`), 401 contre 403, rôles vérifiés par l'API à chaque requête, jeton gardé dans la session Streamlit, déconnexion |
| TP4. n8n | Webhook protégé, IF, e-mail, Google Sheets, planification, HTTP Request et Code : [automation/n8n/](automation/n8n/README.md) |

## Organisation du dépôt

```
FetoVision/
├── ai/
│   ├── configs/            hyperparamètres (YAML)
│   ├── notebooks/          exploration, entraînement sur GPU (Colab ou Kaggle)
│   ├── src/fetovision_ai/  données, découpages, modèles (from scratch), entraînement, export ONNX
│   └── tests/
├── core/fetovision_core/   biométrie, formules cliniques, inférence ONNX (partagé IA + API)
├── backend/app/            API FastAPI : patientes, examens, analyse, rôles, suivi, rapports PDF
├── automation/n8n/         workflows n8n (alertes de croissance, rapport hebdomadaire)
├── frontend/               interface Streamlit (pages, client de l'API, tests)
├── data/                   catalogue, métadonnées, découpages, échantillon (voir data/README.md)
├── docs/                   cahier des charges, décisions, feuille de route
├── scripts/                setup, données, verrous, nnU-Net, vérifications
├── requirements/           dépendances (.in) et versions verrouillées (lock-*.txt)
├── tests/                  règles du dépôt (vérifiées par la CI)
├── models/                 non versionné (voir son README)
└── docker-compose.yml
```

Les rôles R1 à R5 sont ceux du
[cahier des charges v2.1](docs/specifications/Cahier_des_charges_FetoVision_v2.md) (section 10.1).

| Rôle | Dossiers principaux |
|---|---|
| R1 · Données et MLOps | `data/`, `scripts/`, `ai/src/fetovision_ai/data/splits.py`, DVC, MLflow, `export_onnx.py`, notebook GPU, CI |
| R2 · Classification et généralisation (M1) | `ai/src/fetovision_ai/train_classifier.py`, `data/planes.py`, `models/classifiers.py` |
| R3 · Segmentation et biométrie (M2 à M4) | `ai/src/fetovision_ai/train_segmentation.py`, `models/unet.py`, `core/fetovision_core/biometry.py`, `core/fetovision_core/clinical.py`, nnU-Net |
| R4 · Anomalies et explicabilité (M5, M6) | `ai/src/fetovision_ai/train_detection.py`, `ai/configs/yolo_detection.yaml`, Grad-CAM |
| R5 · Plateforme et intégration (M7) | `backend/app/`, `frontend/`, Docker |

## Règles d'équipe

- `main` est protégée : on n'y pousse jamais directement. Une branche par changement
  (`feat/segmentation-attention`, `fix/upload-dicom`…), puis une pull request relue par un autre
  membre. La fusion exige la vérification **CI OK** (détail dans [CONTRIBUTING.md](CONTRIBUTING.md)).
- Avant chaque pull request : `ruff check .` et `python -m pytest -q`.
- Jamais de poids pré-entraînés, jamais de données de patientes réelles dans Git.
- Toute image clinique réelle doit être anonymisée ; son usage suppose un accord écrit et une
  déclaration à la CNDP (loi 09-08).
- Modifier une dépendance : éditer `requirements/*.in`, lancer `python scripts/update_locks.py`
  et committer les verrous avec le `.in` (la CI vérifie qu'ils sont à jour).

## Dépannage

| Problème | Solution |
|---|---|
| Le GPU n'est pas utilisé | Mettre à jour le pilote NVIDIA, puis relancer `setup_windows.bat` |
| Pas de GPU NVIDIA | Entraîner sur Colab ou Kaggle : `ai/notebooks/02_entrainement_gpu_colab_kaggle.ipynb` |
| Mémoire GPU insuffisante | Réduire `train.batch_size`, ou `data.height=192 data.width=288` pour HC18 |
| `nnUNet_raw` non défini | Ouvrir un nouveau terminal après le setup (variables utilisateur Windows) |
| L'interface affiche « API injoignable » | Lancer `start_backend.bat` (ou vérifier `FETOVISION_API_URL`) |
| Analyse : « Aucun modèle ONNX » | Entraîner, exporter, puis cliquer sur « Recharger les modèles » |
| La CI échoue sur une pull request | Ouvrir le job en rouge : chaque vérification explique la correction attendue |
| Repartir de zéro | Supprimer `.venv` puis relancer `setup_windows.bat` |
