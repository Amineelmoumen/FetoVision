"""Régénère les dépendances verrouillées après une modification de requirements/*.in.

    python scripts/update_locks.py              # garde les versions actuelles quand c'est possible
    python scripts/update_locks.py --upgrade    # prend les dernières versions compatibles

Fichiers produits (tous à committer avec le .in modifié, dans la même pull request) :

- requirements/lock-linux.txt et lock-windows.txt : environnement de développement complet
  (IA + API + interface). torch, torchvision et les paquets CUDA en sont retirés : le setup
  les installe à part, avec la variante adaptée au GPU de chaque machine ;
- backend/requirements.txt et frontend/requirements.txt : images Docker de l'API et de
  l'interface Streamlit, alignées sur les versions du verrou Linux.

Nécessite uv (installé par le setup) et un accès à PyPI.
"""
from __future__ import annotations

import argparse
import re
import shutil
import subprocess
import sys
import tempfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DEV_INPUTS = ["requirements/ai.in", "requirements/backend.in", "requirements/frontend.in"]
OVERRIDES = "requirements/overrides.txt"
EXCLUDED = re.compile(r"^(torch|torchvision|triton|nvidia-[\w.-]+|cuda-[\w.-]+)==", re.I)

DEV_HEADER = """\
# Versions verrouillées ({label}, Python 3.12) - FICHIER GÉNÉRÉ, ne pas modifier à la main.
# Installation : uv pip install --no-deps -r requirements/lock-{name}.txt (après torch/torchvision,
# installés à part par le setup avec la variante CUDA adaptée au GPU).
# Régénération après modification de requirements/*.in : python scripts/update_locks.py
"""
DOCKER_HEADER = """\
# Dépendances verrouillées de l'image Docker {what} (Linux, Python 3.12) - FICHIER GÉNÉRÉ.
# Régénération : python scripts/update_locks.py (versions alignées sur requirements/lock-linux.txt)
"""
TARGETS = [
    # (fichier produit, entrées, plateforme, en-tête, verrou dont on reprend les versions)
    ("requirements/lock-linux.txt", DEV_INPUTS, "x86_64-unknown-linux-gnu",
     DEV_HEADER.format(label="Linux x86_64", name="linux"), None),
    ("requirements/lock-windows.txt", DEV_INPUTS, "x86_64-pc-windows-msvc",
     DEV_HEADER.format(label="Windows x64", name="windows"), None),
    ("backend/requirements.txt", ["requirements/docker.in"], "x86_64-unknown-linux-gnu",
     DOCKER_HEADER.format(what="du backend"), "requirements/lock-linux.txt"),
    ("frontend/requirements.txt", ["requirements/frontend.in"], "x86_64-unknown-linux-gnu",
     DOCKER_HEADER.format(what="de l'interface"), "requirements/lock-linux.txt"),
]
PIN = re.compile(r"^([A-Za-z0-9][\w.-]*)==(\S+)", re.M)


def pins(path: Path) -> dict[str, str]:
    if not path.exists():
        return {}
    return {name.lower(): version for name, version in PIN.findall(path.read_text(encoding="utf-8"))}


def strip_excluded(text: str) -> str:
    """Retire les blocs « paquet==version » + commentaires « # via » de torch, CUDA, etc."""
    kept, skipping = [], False
    for line in text.splitlines():
        if not line.startswith(" "):
            skipping = bool(EXCLUDED.match(line))
        if not skipping:
            kept.append(line)
    return "\n".join(kept) + "\n"


def compile_lock(uv: str, output: str, inputs: list[str], platform: str, header: str,
                 align_with: str | None, upgrade: bool) -> None:
    target = ROOT / output
    # Versions de départ (préférences de uv, ignorées avec --upgrade) : celles du fichier actuel,
    # et pour les images Docker celles du verrou Linux, pour tester en CI ce qui tourne en production.
    preferred = pins(target) | (pins(ROOT / align_with) if align_with else {})
    with tempfile.TemporaryDirectory() as tmp:
        work = Path(tmp) / "lock.txt"
        work.write_text("".join(f"{name}=={version}\n" for name, version in sorted(preferred.items())),
                        encoding="utf-8")
        cmd = [uv, "pip", "compile", *inputs, "--python-version", "3.12", "--python-platform", platform,
               "--no-header", "--quiet", "-o", str(work)]
        if output.startswith("requirements/"):
            cmd += ["--override", OVERRIDES]
        if upgrade:
            cmd.append("--upgrade")
        subprocess.run(cmd, cwd=ROOT, check=True)
        body = strip_excluded(work.read_text(encoding="utf-8"))
    target.write_text(header + body, encoding="utf-8", newline="\n")
    print(f"  {output} : {len(PIN.findall(body))} paquets")


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--upgrade", action="store_true", help="dernières versions compatibles")
    args = parser.parse_args()
    uv = shutil.which("uv")
    if uv is None:
        print("uv introuvable : activez l'environnement (.venv) ou installez uv (pip install uv).")
        return 1
    for output, inputs, platform, header, align_with in TARGETS:
        compile_lock(uv, output, inputs, platform, header, align_with, args.upgrade)
    print("Vérifiez le diff (git diff requirements backend frontend) puis committez les .in et les verrous.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
