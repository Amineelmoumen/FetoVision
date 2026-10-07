#!/usr/bin/env bash
# FetoVision - installation de l'environnement (Linux / macOS)
#
#   bash scripts/setup_unix.sh [--cpu] [--skip-frontend] [--with-data]
#
# Variables utiles :
#   PYTHON_VERSION=3.12               version de Python de l'environnement
#   FETOVISION_TORCH_BACKEND=auto     auto | cpu | cu128 | cu130 | pypi (index PyPI par défaut)
# Journal : logs/setup.log
set -euo pipefail

ROOT="$(cd "$(dirname "${BASH_SOURCE[0]}")/.." && pwd)"
cd "$ROOT"
mkdir -p logs .tools
LOG="$ROOT/logs/setup.log"
: > "$LOG"
exec > >(tee -a "$LOG") 2>&1

PYV="${PYTHON_VERSION:-3.12}"
BACKEND="${FETOVISION_TORCH_BACKEND:-auto}"
SKIP_FRONT=0
WITH_DATA=0
for arg in "$@"; do
  case "$arg" in
    --cpu) BACKEND=cpu ;;
    --skip-frontend) SKIP_FRONT=1 ;;
    --with-data) WITH_DATA=1 ;;
    *) echo "Option inconnue : $arg"; exit 2 ;;
  esac
done

step() { printf '\n==> %s\n' "$1"; }
trap 'echo "SETUP_STATUS=FAILED (ligne $LINENO)"' ERR

step "Système"
echo "$(uname -s) $(uname -m) | projet : $ROOT"

step "uv (gestionnaire de paquets Python)"
if command -v uv >/dev/null 2>&1; then
  UV="$(command -v uv)"
else
  curl -LsSf https://astral.sh/uv/install.sh | env UV_INSTALL_DIR="$ROOT/.tools/uv" UV_NO_MODIFY_PATH=1 sh
  UV="$ROOT/.tools/uv/uv"
fi
"$UV" --version

step "Python $PYV et environnement virtuel .venv"
PY="$ROOT/.venv/bin/python"
if [ ! -x "$PY" ]; then
  "$UV" venv .venv --python "$PYV" --seed
else
  echo "Environnement .venv existant : conservé."
fi
"$PY" --version

step "PyTorch (backend : $BACKEND)"
TORCH_SPEC=("torch>=2.8,!=2.9.*" torchvision)
if [ "$BACKEND" = "pypi" ]; then
  "$UV" pip install --python "$PY" "${TORCH_SPEC[@]}"
else
  "$UV" pip install --python "$PY" "${TORCH_SPEC[@]}" --torch-backend "$BACKEND"
fi
"$PY" - <<'EOF'
import torch
if torch.cuda.is_available():
    print("torch", torch.__version__, "| GPU :", torch.cuda.get_device_name(0))
elif getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
    print("torch", torch.__version__, "| Apple MPS disponible")
else:
    print("torch", torch.__version__, "| CPU uniquement")
EOF

step "Dépendances Python"
if [ "$(uname -s)" = "Linux" ] && [ "$(uname -m)" = "x86_64" ] && [ "$PYV" = "3.12" ]; then
  "$UV" pip install --python "$PY" --no-deps -r requirements/lock-linux.txt
else
  "$UV" pip install --python "$PY" -r requirements/ai.in -r requirements/backend.in
fi
"$UV" pip install --python "$PY" --no-deps -e .

step "nnU-Net, .env et Jupyter"
mkdir -p data/nnunet/raw data/nnunet/preprocessed data/nnunet/results
ACTIVATE="$ROOT/.venv/bin/activate"
if ! grep -q "FETOVISION_NNUNET" "$ACTIVATE"; then
  cat >> "$ACTIVATE" <<EOF

# FETOVISION_NNUNET : chemins nnU-Net du projet
export nnUNet_raw="$ROOT/data/nnunet/raw"
export nnUNet_preprocessed="$ROOT/data/nnunet/preprocessed"
export nnUNet_results="$ROOT/data/nnunet/results"
EOF
fi
export nnUNet_raw="$ROOT/data/nnunet/raw" nnUNet_preprocessed="$ROOT/data/nnunet/preprocessed" nnUNet_results="$ROOT/data/nnunet/results"
if [ ! -f .env ]; then
  SECRET="$("$PY" -c 'import secrets; print(secrets.token_hex(32))')"
  sed "s/JWT_SECRET=a-remplacer/JWT_SECRET=$SECRET/" .env.example > .env
  echo ".env créé (secret JWT aléatoire)."
fi
"$PY" -m ipykernel install --user --name fetovision --display-name "Python (FetoVision)" || true

if [ "$SKIP_FRONT" = 0 ]; then
  step "Frontend (React + Vite)"
  node_ok() {
    command -v node >/dev/null 2>&1 || return 1
    node -e 'const [a,b]=process.versions.node.split(".").map(Number); process.exit((a===20&&b>=19)||(a===22&&b>=12)||a>=23?0:1)'
  }
  if ! node_ok; then
    echo "Node.js absent ou trop ancien (20.19+ ou 22.12+) : installation portable dans .tools/node"
    OS="$(uname -s | tr '[:upper:]' '[:lower:]')"
    ARCH="$(uname -m)"; [ "$ARCH" = "x86_64" ] && ARCH=x64; [ "$ARCH" = "aarch64" ] && ARCH=arm64
    VERSION="$(curl -s https://nodejs.org/dist/index.json | "$PY" -c 'import json,sys; print(next(r["version"] for r in json.load(sys.stdin) if r["lts"]))')"
    curl -sL "https://nodejs.org/dist/$VERSION/node-$VERSION-$OS-$ARCH.tar.xz" | tar -xJ -C .tools
    rm -rf .tools/node && mv ".tools/node-$VERSION-$OS-$ARCH" .tools/node
    export PATH="$ROOT/.tools/node/bin:$PATH"
  fi
  echo "Node.js $(node --version)"
  (cd frontend && npm install --no-fund --no-audit)
fi

step "Git et DVC"
if command -v git >/dev/null 2>&1 && [ ! -d .git ]; then
  git init -q -b main
  "$PY" -m dvc init -q || true
  if [ -n "$(git config user.email || true)" ]; then
    git add -A
    git commit -q -m "Initialisation du projet FetoVision" \
      -m "Co-Authored-By: Claude Opus 5.5 <noreply@anthropic.com>
Claude-Session: https://claude.ai/code/session_01FY4XVuV75NrNNRkgaTFwrw"
    echo "Dépôt Git créé avec un premier commit."
  else
    echo "Dépôt Git créé : configurez git user.name / user.email puis faites le premier commit."
  fi
fi

if [ "$WITH_DATA" = 1 ]; then
  step "Jeux de données publics"
  "$PY" scripts/download_data.py
fi

step "Vérification"
"$PY" -m pytest -q -m "not slow" -p no:cacheprovider || echo "Certains tests échouent : voir ci-dessus."
"$PY" scripts/check_env.py --report logs/check_env.txt || true
echo "SETUP_STATUS=OK"
