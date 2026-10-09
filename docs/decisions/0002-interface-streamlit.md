# Décision 0002 : interface en Streamlit, API en FastAPI

- Date : 8 octobre 2026
- Statut : accepté par le porteur de projet
- Remplace : l'interface React + Vite (TypeScript, Tailwind CSS, Recharts) du dépôt initial

## Contexte

L'équipe est composée d'élèves-ingénieurs en IA et data : tout le projet est en Python
(PyTorch, ONNX Runtime, FastAPI), sauf l'interface, écrite en TypeScript avec une seconde
chaîne d'outils (Node.js, npm, Vite). Cette seconde pile alourdissait l'installation
(Node.js portable sous Windows), la CI (build séparé) et la revue de code, pour un public
de démonstration (jury, praticiens) qui a surtout besoin d'écrans clairs et fiables.

## Décision

- L'interface praticien est une application **Streamlit** (`frontend/`), en Python.
- L'API **FastAPI** (`backend/`) reste la seule source de vérité : l'interface ne lit ni la
  base ni les modèles, elle appelle l'API (`FETOVISION_API_URL`). Le compte rendu PDF, les
  calculs cliniques et l'analyse d'image restent côté API.
- Les fonctionnalités de l'interface React sont reprises : patientes (code pseudonyme),
  dossier avec courbe de croissance (Altair), saisie d'examen, compte rendu PDF, analyse
  d'une échographie avec enregistrement des mesures proposées par l'IA, connexion des
  médecins quand `AUTH_ENABLED=true`. S'y ajoute l'analyse des images de démonstration
  versionnées dans `data/sample`.
- Les dépendances de l'interface sont dans `requirements/frontend.in`, verrouillées avec
  le reste (`scripts/update_locks.py`) ; l'image Docker de l'interface utilise exactement
  les versions testées par la CI.

## Conséquences

- Un seul langage et un seul environnement (`.venv`) ; plus de Node.js à installer.
- Tests de l'interface en Python (`frontend/tests`) : client de l'API et pages Streamlit
  (AppTest) exécutés contre la vraie API en mémoire. Un champ renommé côté API fait
  échouer la CI avant la fusion.
- Ports : API sur 8000, interface sur 8501 (`start_all.bat` ou `docker compose up`).
- Limites acceptées : moins de liberté de mise en page qu'avec React ; la session
  (jeton de connexion compris) est perdue au rechargement complet de la page.
- Le code React reste consultable dans l'historique Git.
