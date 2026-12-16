"""Produit les données versionnées de data/ à partir des jeux publics du catalogue.

    python scripts/build_data_sample.py           # régénère data/metadata, data/splits, data/sample
    python scripts/build_data_sample.py --dry-run # télécharge et vérifie sans rien écrire

Résultat, décrit fichier par fichier dans data/MANIFEST.csv (jeu, origine, licence, MD5) :

- data/metadata/<jeu>/ : fichiers officiels de métadonnées (taille du pixel, PC de référence,
  plan, patiente, découpage officiel), recopiés tels quels ;
- data/splits/<jeu>.csv : découpage train / val / test par patiente, soit calculé avec
  fetovision_ai.data.splits et les paramètres d'entraînement (ai/configs/*.yaml), soit fixé par
  l'équipe (découpage de référence .csv du catalogue : contrôlé puis recopié tel quel) ;
- data/sample/<jeu>/ : quelques images (CC BY 4.0) pour les tests et la démonstration,
  prises dans la partie test du découpage.

Seuls les morceaux utiles des archives .zip sont téléchargés (requêtes HTTP Range) : quelques
Mo au lieu de 2,3 Go. Le workflow GitHub « Données » lance ce script et committe le résultat ;
on peut aussi le lancer à la main. Le catalogue (data/catalog.yaml) est contrôlé au passage :
licence et sommes MD5 publiées par Zenodo.
"""
from __future__ import annotations

import argparse
import csv
import fnmatch
import hashlib
import io
import os
import random
import re
import shutil
import sys
import tarfile
import tempfile
import zipfile
from collections import OrderedDict
from dataclasses import asdict, dataclass, fields
from pathlib import Path, PurePosixPath

import requests
import yaml

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "ai" / "src"))

from fetovision_ai.data.splits import grouped_split, patient_split  # noqa: E402
from fetovision_ai.data.tables import (  # noqa: E402
    IMAGE_EXTENSIONS,
    fetal_planes_index,
    find_column,
    plane_from_text,
    read_table,
)

DATA = ROOT / "data"
GENERATED = ("metadata", "splits", "sample")
API_URL = "https://zenodo.org/api/records/{record}"
REDISTRIBUTABLE = {"CC BY 4.0"}  # licences autorisées pour l'échantillon d'images
HC18_LABEL = "Fetal brain"  # HC18 : coupes de la tête


@dataclass
class Entry:
    """Une ligne de data/MANIFEST.csv."""

    path: str
    dataset: str
    kind: str  # metadata | split | image | annotation
    source: str
    license: str
    md5: str = ""
    bytes: int = 0
    label: str = ""
    pixel_size_mm: str = ""
    hc_mm: str = ""
    patient: str = ""
    split: str = ""


@dataclass(frozen=True)
class Hc18Record:
    """Image HC18 : même règle que fetovision_ai.data.hc18.load_records (patiente = préfixe du nom)."""

    name: str
    subject_id: str


def is_hidden(name: str) -> bool:
    """Fichiers parasites des archives créées sur macOS (__MACOSX/, ._fichier)."""
    path = PurePosixPath(name)
    return path.parts[0] == "__MACOSX" or path.name.startswith("._")


def md5_bytes(data: bytes) -> str:
    return hashlib.md5(data, usedforsecurity=False).hexdigest()  # intégrité, pas de sécurité


# ---------------------------------------------------------------------------
# Accès aux fichiers distants
# ---------------------------------------------------------------------------
class RemoteFile(io.RawIOBase):
    """Fichier distant lisible et positionnable, lu par blocs grâce aux requêtes HTTP Range."""

    def __init__(self, session: requests.Session, url: str, size: int, block: int = 1 << 20):
        super().__init__()
        self.session, self.url, self.size, self.block = session, url, size, block
        self.pos = 0
        self.downloaded = 0
        self._cache: OrderedDict[int, bytes] = OrderedDict()

    def readable(self) -> bool:
        return True

    def seekable(self) -> bool:
        return True

    def tell(self) -> int:
        return self.pos

    def seek(self, offset: int, whence: int = io.SEEK_SET) -> int:
        base = {io.SEEK_SET: 0, io.SEEK_CUR: self.pos, io.SEEK_END: self.size}[whence]
        self.pos = max(0, base + offset)
        return self.pos

    def _block(self, index: int) -> bytes:
        if index in self._cache:
            self._cache.move_to_end(index)
            return self._cache[index]
        start = index * self.block
        end = min(self.size, start + self.block) - 1
        res = self.session.get(self.url, headers={"Range": f"bytes={start}-{end}"}, timeout=120)
        if res.status_code != 206:
            raise OSError(f"lecture partielle refusée par le serveur (HTTP {res.status_code})")
        self.downloaded += len(res.content)
        self._cache[index] = res.content
        if len(self._cache) > 32:
            self._cache.popitem(last=False)
        return res.content

    def readinto(self, buffer) -> int:
        n = max(0, min(len(buffer), self.size - self.pos))
        out = bytearray()
        while len(out) < n:
            index, offset = divmod(self.pos + len(out), self.block)
            out += self._block(index)[offset:offset + n - len(out)]
        buffer[:n] = out
        self.pos += n
        return n


class Source:
    """Fichiers des jeux du catalogue : lecture partielle si possible, sinon téléchargement complet."""

    def __init__(self, url_template: str, workdir: Path):
        self.url_template = url_template
        self.workdir = workdir
        self.session = requests.Session()
        self.session.headers["User-Agent"] = "FetoVision-data-sample (projet académique EMSI)"
        self.downloaded = 0

    def url(self, spec: dict, name: str) -> str:
        return self.url_template.format(record=spec["zenodo_record"], name=name)

    def fetch(self, spec: dict, name: str) -> bytes:
        """Fichier complet en mémoire (petits fichiers), MD5 vérifié avec le catalogue."""
        res = self.session.get(self.url(spec, name), timeout=300)
        res.raise_for_status()
        self.downloaded += len(res.content)
        expected = spec["files"][name]
        if md5_bytes(res.content) != expected:
            raise RuntimeError(f"MD5 inattendu pour {name} : le fichier publié ne correspond plus au catalogue")
        return res.content

    def open_remote(self, spec: dict, name: str):
        """Objet fichier pour une archive : lecture partielle (HTTP Range) ou copie locale."""
        url = self.url(spec, name)
        probe = self.session.get(url, headers={"Range": "bytes=0-0"}, timeout=120, stream=True)
        total = re.search(r"/(\d+)$", probe.headers.get("Content-Range", ""))
        probe.close()
        if probe.status_code == 206 and total:
            return RemoteFile(self.session, url, int(total.group(1)))
        return open(self.download(spec, name), "rb")

    def download(self, spec: dict, name: str) -> Path:
        """Téléchargement complet dans un dossier temporaire, MD5 vérifié."""
        target = self.workdir / name
        digest = hashlib.md5(usedforsecurity=False)
        with self.session.get(self.url(spec, name), stream=True, timeout=300) as res:
            res.raise_for_status()
            with open(target, "wb") as f:
                for chunk in res.iter_content(chunk_size=1 << 20):
                    f.write(chunk)
                    digest.update(chunk)
                    self.downloaded += len(chunk)
        if digest.hexdigest() != spec["files"][name]:
            raise RuntimeError(f"MD5 inattendu pour {name} : le fichier publié ne correspond plus au catalogue")
        return target

    def check_zenodo(self, key: str, spec: dict) -> None:
        """Licence et MD5 du catalogue comparés aux informations publiées par Zenodo."""
        try:
            res = self.session.get(API_URL.format(record=spec["zenodo_record"]), timeout=60)
            res.raise_for_status()
            record = res.json()
        except (requests.RequestException, ValueError) as exc:
            print(f"  [{key}] vérification Zenodo impossible ({exc}) : on continue avec le catalogue")
            return
        published = {f.get("key"): str(f.get("checksum", "")).removeprefix("md5:") for f in record.get("files", [])}
        for name, md5 in spec.get("files", {}).items():
            if name in published and published[name] != md5:
                raise RuntimeError(f"[{key}] MD5 de {name} : catalogue {md5}, Zenodo {published[name]}")
        license_id = str((record.get("metadata", {}).get("license") or {}).get("id", "")).lower()
        expected = spec["license"].lower().replace(" ", "-")
        if license_id and license_id != expected:
            raise RuntimeError(f"[{key}] licence Zenodo « {license_id} », catalogue « {spec['license']} »")
        print(f"  [{key}] catalogue conforme à Zenodo (licence {license_id or '?'}, {len(published)} fichiers)")


# ---------------------------------------------------------------------------
# Construction
# ---------------------------------------------------------------------------
class Builder:
    def __init__(self, catalog: dict, source: Source, out: Path, data_dir: Path = DATA):
        self.catalog = catalog
        self.datasets = catalog["datasets"]
        self.plan = catalog["versioned"]
        self.source = source
        self.out = out
        self.data_dir = data_dir  # dossier data/ actuel : on y lit les découpages de référence
        self.entries: list[Entry] = []
        self.max_file = int(self.plan["sample"]["max_file_kb"]) * 1024
        self.seed = int(self.plan["sample"]["seed"])

    def split_config(self, key: str) -> tuple[int, dict]:
        """(graine, section data) de la configuration d'entraînement qui utilise ce découpage."""
        path = self.plan["splits"][key]
        cfg = yaml.safe_load((ROOT / path).read_text(encoding="utf-8"))
        return int(cfg["seed"]), cfg["data"]

    # -- découpages de référence ---------------------------------------------------
    def is_reference_split(self, key: str) -> bool:
        """Découpage fixé par l'équipe (fichier .csv) plutôt que calculé (configuration .yaml)."""
        return str(self.plan["splits"].get(key, "")).endswith(".csv")

    def reference_split(self, key: str, id_column: str, names: set[str] | None = None) -> tuple[bytes, list[dict]]:
        """Lit et contrôle le découpage de référence d'un jeu (octets d'origine + lignes).

        Contrôles : parties connues, une patiente dans une seule partie (hors images exclues),
        aucun doublon et, si `names` est donné, exactement les fichiers du jeu.
        """
        rel = PurePosixPath(self.plan["splits"][key])
        path = self.data_dir / Path(*rel.parts[1:]) if rel.parts[0] == "data" else ROOT / rel
        if not path.is_file():
            raise RuntimeError(f"[{key}] découpage de référence introuvable : {rel}")
        data = path.read_bytes()
        rows = list(csv.DictReader(io.StringIO(data.decode("utf-8"))))
        problems = []
        ids = [r.get(id_column, "") for r in rows]
        if len(ids) != len(set(ids)):
            problems.append("identifiants en double")
        unknown = sorted({r.get("split", "") for r in rows} - {"train", "val", "test", "exclue"})
        if unknown:
            problems.append(f"parties inconnues {unknown}")
        parts_of: dict[str, set[str]] = {}
        for r in rows:
            if r.get("split") != "exclue":
                parts_of.setdefault(r.get("subject", ""), set()).add(r["split"])
        straddling = sorted(s for s, parts in parts_of.items() if len(parts) > 1)
        if straddling:
            problems.append(f"patientes dans plusieurs parties : {straddling[:5]}")
        if names is not None and set(ids) != names:
            problems.append(f"{len(names - set(ids))} fichier(s) du jeu absent(s), "
                            f"{len(set(ids) - names)} inconnu(s)")
        if problems:
            raise RuntimeError(f"[{key}] découpage de référence {rel} invalide : " + " ; ".join(problems))
        return data, rows

    def copy_reference_split(self, key: str, id_column: str, names: set[str] | None = None) -> list[dict]:
        data, rows = self.reference_split(key, id_column, names)
        self.write(f"splits/{key}.csv", data,
                   self.entry(key, "split", f"référence de l'équipe, {self.plan['splits'][key]}"))
        return rows

    # -- écriture -------------------------------------------------------------
    def write(self, rel: str, data: bytes, entry: Entry) -> None:
        target = self.out / rel
        target.parent.mkdir(parents=True, exist_ok=True)
        target.write_bytes(data)
        entry.path, entry.md5, entry.bytes = rel, md5_bytes(data), len(data)
        self.entries.append(entry)

    def write_csv(self, rel: str, header: list[str], rows: list[list], entry: Entry) -> None:
        buffer = io.StringIO()
        writer = csv.writer(buffer, lineterminator="\n")
        writer.writerow(header)
        writer.writerows(rows)
        self.write(rel, buffer.getvalue().encode("utf-8"), entry)

    def entry(self, key: str, kind: str, source: str, **extra) -> Entry:
        return Entry(path="", dataset=key, kind=kind, source=source, license=self.datasets[key]["license"],
                     **{k: "" if v is None else str(v) for k, v in extra.items()})

    def pick(self, candidates: list, count: int, size_of) -> list:
        """Choix reproductible (graine du catalogue) parmi les fichiers assez petits."""
        small = [c for c in candidates if size_of(c) <= self.max_file]
        random.Random(self.seed).shuffle(small)
        return small[:count]

    # -- HC18 -------------------------------------------------------------------
    def hc18(self) -> None:
        key, spec = "hc18", self.datasets["hc18"]
        tables = {}
        for name in self.plan["metadata"][key]:
            data = self.source.fetch(spec, name)
            self.write(f"metadata/{key}/{name}", data, self.entry(key, "metadata", name))
            tables[name] = data
        df = read_table(io.BytesIO(tables["training_set_pixel_size_and_HC.csv"]))
        c_file, c_px = find_column(df, "file"), find_column(df, "pixel")
        c_hc = find_column(df, "circumference", "hc")

        with zipfile.ZipFile(self.source.open_remote(spec, "training_set.zip")) as archive:
            members = {PurePosixPath(i.filename).name: i for i in archive.infolist()
                       if not i.is_dir() and not is_hidden(i.filename)}
            rows = {str(r[c_file]).strip(): r for _, r in df.iterrows()}
            records = [Hc18Record(name, name.split("_")[0]) for name in rows if name in members]
            if self.is_reference_split(key):  # découpage de l'équipe : contrôlé puis recopié tel quel
                reference = self.copy_reference_split(key, "filename", {r.name for r in records})
                split_of = {r["filename"]: r["split"] for r in reference}
            else:
                seed, options = self.split_config(key)
                parts = grouped_split(records, float(options.get("val_fraction", 0.15)),
                                      float(options.get("test_fraction", 0.15)), seed)
                split_of = {rec.name: part for part, recs in zip(("train", "val", "test"), parts) for rec in recs}
                self.write_csv(f"splits/{key}.csv", ["filename", "subject", "split"],
                               [[r.name, r.subject_id, split_of[r.name]]
                                for r in sorted(records, key=lambda r: r.name)],
                               self.entry(key, "split", f"grouped_split, {self.plan['splits'][key]}"))

            # échantillon : images de test réparties sur toute la plage de PC, avec leur annotation
            test = sorted((r for r in records if split_of[r.name] == "test"
                           and members[r.name].file_size <= self.max_file
                           and r.name.replace(".png", "_Annotation.png") in members),
                          key=lambda r: float(rows[r.name][c_hc]))
            count = int(self.plan["sample"][key])
            chosen = [test[round(i * (len(test) - 1) / max(1, count - 1))] for i in range(count)] if test else []
            for rec in dict.fromkeys(chosen):  # sans doublon, dans l'ordre des PC croissants
                row = rows[rec.name]
                info = dict(label=HC18_LABEL, pixel_size_mm=f"{float(row[c_px]):.9g}",
                            hc_mm=f"{float(row[c_hc]):.2f}", patient=rec.subject_id, split="test")
                for kind, name in (("image", rec.name), ("annotation", rec.name.replace(".png", "_Annotation.png"))):
                    member = members[name]
                    self.write(f"sample/{key}/{name}", archive.read(member),
                               self.entry(key, kind, f"training_set.zip:{member.filename}", **info))

    # -- FETAL_PLANES_DB ------------------------------------------------------------
    def planes(self) -> None:
        key, spec = "planes", self.datasets["planes"]
        (archive_name,) = spec["files"]
        with zipfile.ZipFile(self.source.open_remote(spec, archive_name)) as archive:
            infos = [i for i in archive.infolist() if not i.is_dir() and not is_hidden(i.filename)]
            images = {PurePosixPath(i.filename).stem: i for i in infos
                      if PurePosixPath(i.filename).suffix.lower() in IMAGE_EXTENSIONS}
            wanted = self.plan["metadata"][key]
            tables = [i for i in infos if PurePosixPath(i.filename).name in wanted]
            if not tables:
                raise RuntimeError(f"{wanted} introuvable dans {archive_name}")
            for info in tables:
                data = archive.read(info)
                self.write(f"metadata/{key}/{PurePosixPath(info.filename).name}", data,
                           self.entry(key, "metadata", f"{archive_name}:{info.filename}"))
            csv_info = next(i for i in tables if i.filename.endswith(".csv"))
            index = fetal_planes_index(read_table(io.BytesIO(archive.read(csv_info))), images.keys())

            # même découpage que train_classifier : test officiel, validation tirée du train par patiente
            seed, options = self.split_config(key)
            train, val = patient_split(index[index["split"] == "train"], float(options.get("val_fraction", 0.15)), seed)
            split_of = {**dict.fromkeys(train["image"], "train"), **dict.fromkeys(val["image"], "val"),
                        **dict.fromkeys(index.loc[index["split"] == "test", "image"], "test")}
            self.write_csv(f"splits/{key}.csv", ["image", "patient", "split"],
                           [[r.image, r.patient, split_of[r.image]] for r in index.sort_values("image").itertuples()],
                           self.entry(key, "split", f"patient_split, {self.plan['splits'][key]}"))

            # échantillon : une image par classe, prise dans le test officiel
            test = index[index["split"] == "test"]
            for plane in sorted(test["plane"].unique())[: int(self.plan["sample"][key])]:
                rows = sorted(test[test["plane"] == plane].itertuples(), key=lambda r: r.image)
                for row in self.pick(rows, 1, lambda r: images[r.image].file_size):
                    info = images[row.image]
                    self.write(f"sample/{key}/{PurePosixPath(info.filename).name}", archive.read(info),
                               self.entry(key, "image", f"{archive_name}:{info.filename}", label=plane,
                                          patient=row.patient, split="test"))

    # -- jeu africain ----------------------------------------------------------------
    def africa(self) -> None:
        key, spec = "africa", self.datasets["africa"]
        (archive_name,) = spec["files"]
        path = self.source.download(spec, archive_name)  # .tar.xz : pas d'accès partiel possible
        with tarfile.open(path) as archive:
            members = [m for m in archive.getmembers() if m.isfile() and not is_hidden(m.name)]
            patterns = self.plan["metadata"][key]
            tables = [m for m in members if any(fnmatch.fnmatch(PurePosixPath(m.name).name, p) for p in patterns)]
            if not tables:
                raise RuntimeError(f"aucun tableau {patterns} dans {archive_name}")
            images = {PurePosixPath(m.name).stem: m for m in members
                      if PurePosixPath(m.name).suffix.lower() in IMAGE_EXTENSIONS}
            for member in sorted(tables, key=lambda m: m.name):
                self.write(f"metadata/{key}/{PurePosixPath(member.name).name}", archive.extractfile(member).read(),
                           self.entry(key, "metadata", f"{archive_name}:{member.name}"))
            # même lecture que fetovision_ai.data.planes.load_africa (premier tableau trouvé)
            table = sorted(tables, key=lambda m: m.name)[0]
            df = read_table(io.BytesIO(archive.extractfile(table).read()))
            c_img, c_plane = find_column(df, "image", "file", "name"), find_column(df, "plane", "class", "label")
            c_patient = find_column(df, "patient", required=False)
            by_plane: dict[str, list] = {}
            for _, r in df.iterrows():
                stem, plane = PurePosixPath(str(r[c_img]).strip()).stem, plane_from_text(r[c_plane])
                if stem in images and plane:
                    by_plane.setdefault(plane, []).append((stem, str(r[c_patient]) if c_patient else stem))
            for plane in sorted(by_plane)[: int(self.plan["sample"][key])]:
                for stem, patient in self.pick(sorted(by_plane[plane]), 1, lambda c: images[c[0]].size):
                    member = images[stem]
                    self.write(f"sample/{key}/{PurePosixPath(member.name).name}", archive.extractfile(member).read(),
                               self.entry(key, "image", f"{archive_name}:{member.name}", label=plane,
                                          patient=patient, split="external"))

    # -- ensemble ----------------------------------------------------------------
    def run(self, check_zenodo: bool) -> list[Entry]:
        built = ("hc18", "planes", "africa")
        for key in built:
            spec = self.datasets[key]
            print(f"\n=== {spec['title']} ({spec['license']}) ===")
            if check_zenodo:
                self.source.check_zenodo(key, spec)
            getattr(self, key)()
        # découpages de référence des jeux qui n'ont rien d'autre de versionné (ACOUSLIC-AI : 38 Go)
        for key in self.plan["splits"]:
            if key not in built and self.is_reference_split(key):
                rows = self.copy_reference_split(key, "uuid")
                print(f"\n=== {self.datasets[key]['title']} : découpage de référence recopié ({len(rows)} cas) ===")
        self.validate()
        return self.entries

    def validate(self) -> None:
        sample = [e for e in self.entries if e.path.startswith("sample/")]
        bad_license = sorted({e.dataset for e in sample if e.license not in REDISTRIBUTABLE})
        if bad_license:
            raise RuntimeError(f"licence non redistribuable dans l'échantillon : {bad_license}")
        total = sum(e.bytes for e in sample)
        if total > float(self.plan["sample"]["max_total_mb"]) * 1e6:
            raise RuntimeError(f"échantillon trop volumineux : {total / 1e6:.1f} Mo")
        names = [e.path for e in self.entries]
        if len(names) != len(set(names)):
            raise RuntimeError("deux fichiers produits portent le même nom")


def write_manifest(entries: list[Entry], out: Path) -> None:
    columns = [f.name for f in fields(Entry)]
    with open(out / "MANIFEST.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=columns, lineterminator="\n")
        writer.writeheader()
        for entry in sorted(entries, key=lambda e: e.path):
            writer.writerow(asdict(entry))


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--dry-run", action="store_true", help="ne rien écrire dans data/")
    parser.add_argument("--out", default=str(DATA), help=argparse.SUPPRESS)  # tests
    parser.add_argument("--no-zenodo-check", action="store_true", help=argparse.SUPPRESS)  # tests hors ligne
    args = parser.parse_args()

    out = Path(args.out)
    catalog = yaml.safe_load((out / "catalog.yaml").read_text(encoding="utf-8"))
    url_template = os.environ.get("FETOVISION_DATA_URL", catalog["zenodo_url"])
    with tempfile.TemporaryDirectory() as tmp:
        staging = Path(tmp) / "data"
        source = Source(url_template, Path(tmp))
        entries = Builder(catalog, source, staging, data_dir=out).run(check_zenodo=not args.no_zenodo_check)
        sample_mb = sum(e.bytes for e in entries if e.kind in ("image", "annotation")) / 1e6
        print(f"\n{len(entries)} fichiers produits (échantillon : {sample_mb:.1f} Mo), "
              f"{source.downloaded / 1e6:.1f} Mo téléchargés.")
        if args.dry_run:
            return 0
        for name in GENERATED:  # pas de fichier périmé : les dossiers produits sont remplacés en entier
            shutil.rmtree(out / name, ignore_errors=True)
            if (staging / name).exists():
                shutil.copytree(staging / name, out / name)
        write_manifest(entries, out)
    print("data/ mis à jour : vérifiez avec « python -m pytest tests/test_project_rules.py -q ».")
    return 0


if __name__ == "__main__":
    sys.exit(main())
