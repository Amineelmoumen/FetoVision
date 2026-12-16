"""Téléchargement des jeux de données décrits dans data/catalog.yaml (reprise + contrôle d'intégrité).

    python scripts/download_data.py                 # jeux « utilisé » : hc18 + planes + africa (≈ 2,3 Go)
    python scripts/download_data.py hc18 africa     # seulement certains jeux
    python scripts/download_data.py acouslic        # ACOUSLIC-AI v1.1 (38 Go, à la demande)
    python scripts/download_data.py --prepares      # jeux préparés par l'équipe (Drive, ≈ 2,1 Go)
    python scripts/download_data.py hc18_v2 hc18_structures   # seulement certains jeux préparés
    python scripts/download_data.py --list          # tous les jeux du catalogue et leur statut

Jeux publics : Zenodo, sommes MD5 vérifiées. Jeux préparés (section « prepared » du catalogue) :
Google Drive de l'équipe (lien partagé, sans compte), taille et MD5 connus vérifiés.
Les archives sont extraites dans data/raw/<jeu>/ puis supprimées (--keep-archives pour les garder).
Respectez les licences du catalogue (data/README.md) et citez chaque jeu utilisé dans le rapport.
"""
from __future__ import annotations

import argparse
import hashlib
import html
import re
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path
from urllib.parse import urlencode

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
CATALOG = ROOT / "data" / "catalog.yaml"
RAW = ROOT / "data" / "raw"
DOWNLOADS = ROOT / "data" / "downloads"


def load_catalog(path: Path = CATALOG) -> dict:
    with open(path, encoding="utf-8") as f:
        return yaml.safe_load(f)


CATALOG_DATA = load_catalog()
URL = CATALOG_DATA["zenodo_url"]
# Jeux téléchargeables : ceux dont le catalogue donne les fichiers et leurs MD5
DATASETS = {key: spec for key, spec in CATALOG_DATA["datasets"].items() if spec.get("files")}
DEFAULT = [key for key, spec in DATASETS.items() if spec.get("status") == "utilisé"]
# Jeux préparés par l'équipe, rangés sur le Google Drive (identifiant et taille de chaque fichier)
PREPARED = CATALOG_DATA.get("prepared", {}).get("datasets", {})
DRIVE_URL = CATALOG_DATA.get("prepared", {}).get("drive_url", "")


def md5sum(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5(usedforsecurity=False)  # contrôle d'intégrité : Zenodo publie des sommes MD5
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def is_intact(path: Path, expected_md5: str | None, expected_bytes: int | None = None) -> bool:
    """Taille puis MD5 (quand on les connaît) conformes au catalogue."""
    if not path.exists() or (expected_bytes is not None and path.stat().st_size != expected_bytes):
        return False
    return expected_md5 is None or md5sum(path) == expected_md5


def download(url: str, target: Path, expected_md5: str | None, retries: int = 5,
             expected_bytes: int | None = None) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if is_intact(target, expected_md5, expected_bytes):
        print(f"  déjà téléchargé : {target.name}")
        return
    part = target.with_suffix(target.suffix + ".part")
    for attempt in range(1, retries + 1):
        try:
            done = part.stat().st_size if part.exists() else 0
            headers = {"Range": f"bytes={done}-"} if done else {}
            with requests.get(url, stream=True, headers=headers, timeout=60) as r:
                if r.status_code == 416:  # déjà complet
                    break
                r.raise_for_status()
                if "text/html" in r.headers.get("Content-Type", "") and not target.name.endswith(".html"):
                    raise RuntimeError("page web reçue au lieu du fichier : lien de partage retiré ou fichier "
                                       "déplacé sur le Drive (voir data/catalog.yaml, section prepared)")
                if done and r.status_code != 206:  # le serveur ignore la reprise
                    done = 0
                total = int(r.headers.get("Content-Length", 0)) + done
                mode = "ab" if done else "wb"
                t0, last = time.time(), 0.0
                with open(part, mode) as f:
                    for block in r.iter_content(chunk_size=1024 * 1024):
                        f.write(block)
                        done += len(block)
                        now = time.time()
                        if now - last > 2:
                            pct = f"{100 * done / total:5.1f} %" if total else ""
                            speed = (done / 1e6) / max(1e-6, now - t0)
                            print(f"\r  {target.name} : {done / 1e6:8.1f} Mo {pct}  ({speed:.1f} Mo/s)   ",
                                  end="", flush=True)
                            last = now
            print()
            break
        except (requests.RequestException, OSError) as exc:
            print(f"\n  tentative {attempt}/{retries} échouée : {exc}")
            if attempt == retries:
                raise
            time.sleep(5 * attempt)
    size = part.stat().st_size
    if expected_bytes is not None and size != expected_bytes:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"taille incorrecte pour {target.name} ({size} octets au lieu de {expected_bytes}) : "
                           "le fichier a changé sur le Drive, mettez à jour data/catalog.yaml")
    if expected_md5 is not None:
        digest = md5sum(part)
        if digest != expected_md5:
            part.unlink(missing_ok=True)
            raise RuntimeError(f"MD5 incorrect pour {target.name} ({digest} au lieu de {expected_md5})")
    part.replace(target)
    print(f"  OK ({'MD5' if expected_md5 else 'taille'} vérifié{'' if expected_md5 else 'e'}) : {target.name}")


def extract(archive: Path, dest: Path) -> None:
    print(f"  extraction de {archive.name} ...")
    dest.mkdir(parents=True, exist_ok=True)
    if archive.suffix == ".zip":
        with zipfile.ZipFile(archive) as z:
            z.extractall(dest)  # nosec B202 # zipfile neutralise les chemins absolus et « .. »
    elif archive.name.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            t.extractall(dest, filter="data")  # refuse les liens et les chemins qui sortent de dest
    else:
        shutil.copy2(archive, dest / archive.name)


def fetch(key: str, keep_archives: bool) -> None:
    spec = DATASETS[key]
    dest = RAW / spec["dest"]
    marker = dest / ".complete"
    print(f"\n=== {spec['title']} [{spec['size']}, {spec['license']}] ===")
    if marker.exists():
        print(f"  déjà prêt dans {dest}")
        return
    for name, md5 in spec["files"].items():
        archive = DOWNLOADS / spec["dest"] / name
        download(URL.format(record=spec["zenodo_record"], name=name), archive, md5)
        if name.endswith((".zip", ".tar.xz", ".tar.gz", ".tgz", ".tar")):
            extract(archive, dest)
            if not keep_archives:
                archive.unlink()
        else:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(archive, dest / name)
    marker.write_text(f"Zenodo record {spec['zenodo_record']}\n", encoding="utf-8")
    print(f"  prêt : {dest}")


def drive_direct_url(file_id: str) -> str:
    """Adresse de téléchargement direct d'un fichier partagé par lien sur le Drive.

    Pour un gros fichier, le Drive peut répondre par une page « impossible d'analyser ce fichier » :
    on suit alors son formulaire de confirmation (comme le bouton « Télécharger quand même »).
    """
    url = DRIVE_URL.format(id=file_id)
    with requests.get(url, stream=True, timeout=60) as r:
        r.raise_for_status()
        if "text/html" not in r.headers.get("Content-Type", ""):
            return url
        page = r.text
    form = re.search(r'<form[^>]*action="([^"]+)"', page)
    fields = {k: html.unescape(v) for k, v in re.findall(r'<input[^>]*name="([^"]+)"[^>]*value="([^"]*)"', page)}
    if not form or "id" not in fields:
        raise RuntimeError("le Drive renvoie une page web : lien de partage retiré, fichier déplacé ou quota de "
                           "téléchargement dépassé (réessayer plus tard)")
    return html.unescape(form.group(1)) + "?" + urlencode(fields)


def fetch_prepared(key: str, keep_archives: bool) -> None:
    """Jeu préparé par l'équipe : fichiers du Google Drive (lien partagé), taille et MD5 contrôlés."""
    spec = PREPARED[key]
    dest = RAW / spec["dest"]
    marker = dest / ".complete"
    origin = CATALOG_DATA["datasets"][spec["from"]]
    print(f"\n=== {spec['title']} [{spec['version']}, {size_of(spec)}, {origin['license']}] ===")
    if marker.exists() and marker.read_text(encoding="utf-8").strip() == spec["version"]:
        print(f"  déjà prêt dans {dest}")
        return
    for name, info in spec["files"].items():
        archive = DOWNLOADS / spec["dest"] / name
        if not is_intact(archive, info.get("md5"), int(info["bytes"])):
            download(drive_direct_url(info["drive_id"]), archive, info.get("md5"), expected_bytes=int(info["bytes"]))
        if name.endswith(".zip"):
            extract(archive, dest)
            if not keep_archives:
                archive.unlink()
        else:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(archive, dest / name)
    marker.write_text(spec["version"] + "\n", encoding="utf-8")
    print(f"  prêt : {dest}")


def size_of(spec: dict) -> str:
    if spec.get("size"):
        return spec["size"]
    total = sum(int(f["bytes"]) for f in spec.get("files", {}).values())
    text = f"{total / 1e9:.1f} Go" if total > 1e9 else f"{total / 1e6:.0f} Mo"
    return text.replace(".", ",")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", help=f"parmi {list(DATASETS) + list(PREPARED)} (défaut : {DEFAULT})")
    p.add_argument("--prepares", action="store_true", help=f"tous les jeux préparés par l'équipe : {list(PREPARED)}")
    p.add_argument("--list", action="store_true", help="affiche les jeux disponibles")
    p.add_argument("--keep-archives", action="store_true")
    args = p.parse_args()
    if args.list:
        for key, spec in CATALOG_DATA["datasets"].items():
            how = f"python scripts/download_data.py {key}" if key in DATASETS else "non téléchargeable par ce script"
            print(f"{key:21s} {spec.get('status', ''):13s} {spec.get('size', ''):>7s}  {spec.get('license', ''):16s} "
                  f"{spec['title']}  [{how}]")
        for key, spec in PREPARED.items():
            license_ = CATALOG_DATA["datasets"][spec["from"]]["license"]
            print(f"{key:21s} {'préparé':13s} {size_of(spec):>7s}  {license_:16s} "
                  f"{spec['title']}, {spec['version']}  [python scripts/download_data.py {key}]")
        return
    keys = (args.datasets or ([] if args.prepares else DEFAULT)) + (list(PREPARED) if args.prepares else [])
    unknown = [k for k in keys if k not in DATASETS and k not in PREPARED]
    if unknown:
        sys.exit(f"Jeu(x) inconnu(s) : {unknown}. Choix : {list(DATASETS) + list(PREPARED)}")
    failed = []
    for key in dict.fromkeys(keys):
        try:
            (fetch_prepared if key in PREPARED else fetch)(key, args.keep_archives)
        except Exception as exc:  # noqa: BLE001 (on continue avec les autres jeux)
            print(f"  ÉCHEC {key} : {exc}")
            failed.append(key)
    if failed:
        sys.exit(f"\nÉchec pour : {failed} (relancez la même commande : le téléchargement reprend).")
    print("\nTous les jeux demandés sont prêts dans data/raw/.")


if __name__ == "__main__":
    main()
