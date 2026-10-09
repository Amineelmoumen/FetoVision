"""Téléchargement des jeux de données publics décrits dans data/catalog.yaml (reprise + MD5).

    python scripts/download_data.py                 # jeux « utilisé » : hc18 + planes + africa (≈ 2,3 Go)
    python scripts/download_data.py hc18 africa     # seulement certains jeux
    python scripts/download_data.py acouslic        # ACOUSLIC-AI v1.1 (38 Go, à la demande)
    python scripts/download_data.py --list          # tous les jeux du catalogue et leur statut

Les archives sont extraites dans data/raw/<jeu>/ puis supprimées (--keep-archives pour les garder).
Respectez les licences du catalogue (data/README.md) et citez chaque jeu utilisé dans le rapport.
"""
from __future__ import annotations

import argparse
import hashlib
import shutil
import sys
import tarfile
import time
import zipfile
from pathlib import Path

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


def md5sum(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5(usedforsecurity=False)  # contrôle d'intégrité : Zenodo publie des sommes MD5
    with open(path, "rb") as f:
        for block in iter(lambda: f.read(chunk), b""):
            h.update(block)
    return h.hexdigest()


def download(url: str, target: Path, expected_md5: str, retries: int = 5) -> None:
    target.parent.mkdir(parents=True, exist_ok=True)
    if target.exists() and md5sum(target) == expected_md5:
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
    digest = md5sum(part)
    if digest != expected_md5:
        part.unlink(missing_ok=True)
        raise RuntimeError(f"MD5 incorrect pour {target.name} ({digest} au lieu de {expected_md5})")
    part.replace(target)
    print(f"  OK (MD5 vérifié) : {target.name}")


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


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", help=f"parmi {list(DATASETS)} (défaut : {DEFAULT})")
    p.add_argument("--list", action="store_true", help="affiche les jeux disponibles")
    p.add_argument("--keep-archives", action="store_true")
    args = p.parse_args()
    if args.list:
        for key, spec in CATALOG_DATA["datasets"].items():
            how = f"python scripts/download_data.py {key}" if key in DATASETS else "non téléchargeable par ce script"
            print(f"{key:21s} {spec.get('status', ''):13s} {spec.get('size', ''):>7s}  {spec.get('license', ''):16s} "
                  f"{spec['title']}  [{how}]")
        return
    keys = args.datasets or DEFAULT
    unknown = [k for k in keys if k not in DATASETS]
    if unknown:
        sys.exit(f"Jeu(x) inconnu(s) : {unknown}. Choix : {list(DATASETS)}")
    failed = []
    for key in keys:
        try:
            fetch(key, args.keep_archives)
        except Exception as exc:  # noqa: BLE001 (on continue avec les autres jeux)
            print(f"  ÉCHEC {key} : {exc}")
            failed.append(key)
    if failed:
        sys.exit(f"\nÉchec pour : {failed} (relancez la même commande : le téléchargement reprend).")
    print("\nTous les jeux demandés sont prêts dans data/raw/.")


if __name__ == "__main__":
    main()
