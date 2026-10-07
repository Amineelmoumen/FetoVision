"""Téléchargement des jeux de données publics depuis Zenodo (reprise + vérification MD5).

    python scripts/download_data.py                 # hc18 + planes + africa (≈ 2,3 Go)
    python scripts/download_data.py hc18 africa     # seulement certains jeux
    python scripts/download_data.py acouslic        # ACOUSLIC-AI v1.1 (38 Go, à la demande)
    python scripts/download_data.py --list

Les archives sont extraites dans data/raw/<jeu>/ puis supprimées (--keep-archives pour les garder).
Respectez les licences : CC BY 4.0 (HC18, FETAL_PLANES_DB, Afrique), CC BY-NC-SA 4.0 (ACOUSLIC-AI).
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

ROOT = Path(__file__).resolve().parents[1]
RAW = ROOT / "data" / "raw"
DOWNLOADS = ROOT / "data" / "downloads"
URL = "https://zenodo.org/records/{record}/files/{name}?download=1"

DATASETS = {
    "hc18": {
        "title": "HC18 - périmètre céphalique (van den Heuvel et al., 2018)",
        "record": "1327317", "dest": "hc18", "license": "CC BY 4.0", "size": "177 Mo",
        "files": {
            "training_set.zip": "00eb8198b9a505b2b3a6dfc740382497",
            "training_set_pixel_size_and_HC.csv": "c0761518fece2bd2d2ad4218f2cd9777",
            "test_set.zip": "8402af5d137ef40a2888c1011ef3fe7e",
            "test_set_pixel_size.csv": "8476dc198cc6542f26c57e87faeee033",
        },
    },
    "planes": {
        "title": "FETAL_PLANES_DB - plans standard (Burgos-Artizzu et al., 2020)",
        "record": "3904280", "dest": "fetal_planes_db", "license": "CC BY 4.0", "size": "2,1 Go",
        "files": {"FETAL_PLANES_ZENODO.zip": "2a5fcc2cefb789bcc0f6c1f73e0ea43f"},
    },
    "africa": {
        "title": "Plans fœtaux de 5 pays africains (Sendra-Balcells et al., 2023)",
        "record": "7540448", "dest": "africa", "license": "CC BY 4.0", "size": "43 Mo",
        "files": {"Zenodo_dataset.tar.xz": "8777c3430bfb0b9be5fa80927c2a2675"},
    },
    "acouslic": {
        "title": "ACOUSLIC-AI v1.1 - périmètre abdominal sur balayages (MICCAI 2024)",
        "record": "12697994", "dest": "acouslic", "license": "CC BY-NC-SA 4.0", "size": "38 Go",
        "files": {"acouslic-ai-train-set.zip": "3e3209f8ca55e83aa74ba3753810a6bf"},
        "on_demand": True,
    },
}
DEFAULT = ["hc18", "planes", "africa"]


def md5sum(path: Path, chunk: int = 8 * 1024 * 1024) -> str:
    h = hashlib.md5()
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
            z.extractall(dest)
    elif archive.name.endswith((".tar.xz", ".tar.gz", ".tgz", ".tar")):
        with tarfile.open(archive) as t:
            kwargs = {"filter": "data"} if hasattr(tarfile, "data_filter") else {}
            t.extractall(dest, **kwargs)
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
        download(URL.format(record=spec["record"], name=name), archive, md5)
        if name.endswith((".zip", ".tar.xz", ".tar.gz", ".tgz", ".tar")):
            extract(archive, dest)
            if not keep_archives:
                archive.unlink()
        else:
            dest.mkdir(parents=True, exist_ok=True)
            shutil.copy2(archive, dest / name)
    marker.write_text(f"Zenodo record {spec['record']}\n", encoding="utf-8")
    print(f"  prêt : {dest}")


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument("datasets", nargs="*", help=f"parmi {list(DATASETS)} (défaut : {DEFAULT})")
    p.add_argument("--list", action="store_true", help="affiche les jeux disponibles")
    p.add_argument("--keep-archives", action="store_true")
    args = p.parse_args()
    if args.list:
        for key, s in DATASETS.items():
            extra = " (à la demande)" if s.get("on_demand") else ""
            print(f"{key:9s} {s['size']:>7s}  {s['license']:16s} {s['title']}{extra}")
        return
    keys = args.datasets or DEFAULT
    unknown = [k for k in keys if k not in DATASETS]
    if unknown:
        sys.exit(f"Jeu(x) inconnu(s) : {unknown}. Choix : {list(DATASETS)}")
    failed = []
    for key in keys:
        try:
            fetch(key, args.keep_archives)
        except Exception as exc:  # on continue avec les autres jeux
            print(f"  ÉCHEC {key} : {exc}")
            failed.append(key)
    if failed:
        sys.exit(f"\nÉchec pour : {failed} (relancez la même commande : le téléchargement reprend).")
    print("\nTous les jeux demandés sont prêts dans data/raw/.")


if __name__ == "__main__":
    main()
