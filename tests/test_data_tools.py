"""scripts/build_data_sample.py sur des archives miniatures servies en local.

Le serveur de test accepte les requêtes HTTP Range comme Zenodo : on vérifie la lecture
partielle des .zip, le découpage par patiente, le choix de l'échantillon et le manifeste,
sans réseau ni vraies données.
"""
from __future__ import annotations

import csv
import hashlib
import importlib.util
import io
import struct
import sys
import tarfile
import threading
import zipfile
import zlib
from http.server import BaseHTTPRequestHandler, ThreadingHTTPServer
from pathlib import Path
from urllib.parse import urlparse

import pytest
import yaml

ROOT = Path(__file__).resolve().parents[1]
PLANES = ["Fetal abdomen", "Fetal brain", "Fetal femur", "Fetal thorax", "Maternal cervix", "Other"]


def load_script():
    spec = importlib.util.spec_from_file_location("build_data_sample", ROOT / "scripts" / "build_data_sample.py")
    module = importlib.util.module_from_spec(spec)
    sys.modules[spec.name] = module  # requis par @dataclass
    spec.loader.exec_module(module)
    return module


def png(seed: int, size: int = 16) -> bytes:
    """Petite image PNG en niveaux de gris, sans dépendance."""
    rows = b"".join(b"\x00" + bytes((seed * 7 + x * 3 + y * 5) % 256 for x in range(size)) for y in range(size))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    header = struct.pack(">IIBBBBB", size, size, 8, 0, 0, 0, 0)
    return b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", header) + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b"")


def zip_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with zipfile.ZipFile(buffer, "w", zipfile.ZIP_DEFLATED) as z:
        for name, data in files.items():
            z.writestr(name, data)
    return buffer.getvalue()


def tar_xz_bytes(files: dict[str, bytes]) -> bytes:
    buffer = io.BytesIO()
    with tarfile.open(fileobj=buffer, mode="w:xz") as t:
        for name, data in files.items():
            info = tarfile.TarInfo(name)
            info.size = len(data)
            t.addfile(info, io.BytesIO(data))
    return buffer.getvalue()


def fake_datasets() -> dict[str, dict[str, bytes]]:
    hc18_rows, train = ["filename,pixel size(mm),head circumference (mm)"], {}
    for s in range(10):
        for suffix in ("HC", "2HC")[: 1 + s % 2]:
            name = f"{s:03d}_{suffix}.png"
            train[f"training_set/{name}"] = png(s)
            train[f"training_set/{name.replace('.png', '_Annotation.png')}"] = png(s + 100)
            hc18_rows.append(f"{name},0.{100 + s},{150 + 15 * s}.5")
    planes_rows, images = ["Image_name;Patient_num;Plane;Brain_plane;Operator;US_Machine;Train "], {}
    for p in range(12):
        for k, plane in enumerate(PLANES):
            name = f"Patient{p:05d}_Plane{k}_1_of_1"
            images[f"Images/{name}.png"] = png(p * 6 + k)
            planes_rows.append(f"{name};{p};{plane};Not A Brain;Op. 1;Voluson E6;{int(p < 8)} ")
    images["__MACOSX/Images/._Patient00011_Plane0_1_of_1.png"] = b"resource fork"
    images["README.md"] = b"# Fetal_Planes_DB"
    africa_rows, africa = ["Filename,Plane,Patient_num,Center"], {}
    for i, plane in enumerate(PLANES[:4] * 2):
        africa[f"Zenodo_dataset/Malawi/MW_{i}.png"] = png(200 + i)
        africa_rows.append(f"MW_{i}.png,{plane},{i},Malawi")
    return {
        "1327317": {
            "training_set.zip": zip_bytes(train),
            # comme le vrai fichier : fins de ligne Windows, recopiées telles quelles
            "training_set_pixel_size_and_HC.csv": ("\r\n".join(hc18_rows) + "\r\n").encode(),
            "test_set.zip": zip_bytes({"test_set/000_HC.png": png(1)}),
            "test_set_pixel_size.csv": b"filename,pixel size(mm)\n000_HC.png,0.15\n",
        },
        "3904280": {"FETAL_PLANES_ZENODO.zip": zip_bytes({
            "FETAL_PLANES_DB_data.csv": ("\n".join(planes_rows) + "\n").encode(), **images})},
        "7540448": {"Zenodo_dataset.tar.xz": tar_xz_bytes({
            "Zenodo_dataset/African_planes_database.csv": ("\n".join(africa_rows) + "\n").encode(), **africa})},
    }


class RangeServer:
    """Serveur HTTP local qui répond aux requêtes Range (206) comme Zenodo."""

    def __init__(self, files: dict[str, bytes]):
        self.files, self.log = files, []
        outer = self

        class Handler(BaseHTTPRequestHandler):
            def do_GET(self):  # noqa: N802 (nom imposé par http.server)
                data = outer.files.get(urlparse(self.path).path)
                if data is None:
                    self.send_error(404)
                    return
                wanted = self.headers.get("Range")
                if wanted:
                    start, end = wanted.removeprefix("bytes=").split("-")
                    start, end = int(start), min(int(end or len(data) - 1), len(data) - 1)
                    body = data[start:end + 1]
                    self.send_response(206)
                    self.send_header("Content-Range", f"bytes {start}-{end}/{len(data)}")
                else:
                    body = data
                    self.send_response(200)
                outer.log.append((urlparse(self.path).path.rsplit("/", 1)[-1], wanted is not None, len(body)))
                self.send_header("Content-Length", str(len(body)))
                self.end_headers()
                self.wfile.write(body)

            def log_message(self, *args):
                pass

        self.httpd = ThreadingHTTPServer(("127.0.0.1", 0), Handler)
        self.thread = threading.Thread(target=self.httpd.serve_forever, daemon=True)

    def __enter__(self):
        self.thread.start()
        return self

    def __exit__(self, *exc):
        self.httpd.shutdown()
        self.httpd.server_close()

    @property
    def url(self) -> str:
        return f"http://127.0.0.1:{self.httpd.server_address[1]}/records/{{record}}/files/{{name}}"


def read_manifest(out: Path) -> dict[str, dict]:
    with open(out / "MANIFEST.csv", encoding="utf-8", newline="") as f:
        return {row["path"]: row for row in csv.DictReader(f)}


def read_csv(path: Path) -> list[dict]:
    with open(path, encoding="utf-8", newline="") as f:
        return list(csv.DictReader(f))


HC18_REFERENCE = "filename,subject,split\n" + "".join(
    f"{s:03d}_{suffix}.png,{s:03d},{'exclue' if (s, suffix) == (1, '2HC') else part}\n"
    for s, part in enumerate(["train"] * 6 + ["val"] * 2 + ["test"] * 2)
    for suffix in ("HC", "2HC")[: 1 + s % 2])
ACOUSLIC_REFERENCE = "uuid,subject,split\ncas-1,0,train\ncas-2,0,train\ncas-3,1,val\ncas-4,2,test\n"


def write_references(out: Path, hc18: str = HC18_REFERENCE, acouslic: str = ACOUSLIC_REFERENCE) -> None:
    """Découpages de référence de l'équipe, déjà présents dans data/splits/ (comme dans le dépôt)."""
    (out / "splits").mkdir(parents=True, exist_ok=True)
    (out / "splits" / "hc18.csv").write_text(hc18, encoding="utf-8")
    (out / "splits" / "acouslic.csv").write_text(acouslic, encoding="utf-8")


@pytest.fixture()
def built(tmp_path, monkeypatch):
    datasets = fake_datasets()
    catalog = yaml.safe_load((ROOT / "data" / "catalog.yaml").read_text(encoding="utf-8"))
    for spec in catalog["datasets"].values():  # MD5 des archives miniatures
        files = datasets.get(str(spec.get("zenodo_record")))
        if files and spec.get("files"):
            spec["files"] = {name: hashlib.md5(files[name], usedforsecurity=False).hexdigest() for name in files}
    out = tmp_path / "data"
    out.mkdir()
    (out / "catalog.yaml").write_text(yaml.safe_dump(catalog, allow_unicode=True), encoding="utf-8")
    (out / "sample").mkdir()
    (out / "sample" / "obsolete.png").write_bytes(b"old")  # doit disparaître
    write_references(out)
    served = {f"/records/{rec}/files/{name}": data for rec, files in datasets.items() for name, data in files.items()}
    script = load_script()
    with RangeServer(served) as server:
        monkeypatch.setenv("FETOVISION_DATA_URL", server.url)
        manifests = []
        for _ in range(2):  # deux exécutions : le résultat doit être identique
            monkeypatch.setattr(sys, "argv", ["build_data_sample.py", "--out", str(out), "--no-zenodo-check"])
            assert script.main() == 0
            manifests.append((out / "MANIFEST.csv").read_bytes())
        assert manifests[0] == manifests[1], "deux exécutions successives doivent donner le même manifeste"
        return out, server.log


def test_manifest_describes_every_file(built):
    out, _ = built
    manifest = read_manifest(out)
    on_disk = {p.relative_to(out).as_posix() for p in out.rglob("*") if p.is_file()}
    assert on_disk - {"catalog.yaml", "MANIFEST.csv"} == set(manifest)
    assert "sample/obsolete.png" not in on_disk
    for path, row in manifest.items():
        data = (out / path).read_bytes()
        assert hashlib.md5(data, usedforsecurity=False).hexdigest() == row["md5"] and len(data) == int(row["bytes"])
        assert row["license"] == ("CC BY-NC-SA 4.0" if row["dataset"] == "acouslic" else "CC BY 4.0")
    assert {"metadata/hc18/training_set_pixel_size_and_HC.csv", "metadata/hc18/test_set_pixel_size.csv",
            "metadata/planes/FETAL_PLANES_DB_data.csv", "metadata/africa/African_planes_database.csv",
            "splits/hc18.csv", "splits/planes.csv", "splits/acouslic.csv"} <= set(manifest)


def test_reference_splits_are_copied_unchanged(built):
    out, _ = built
    assert (out / "splits" / "hc18.csv").read_text(encoding="utf-8") == HC18_REFERENCE
    assert (out / "splits" / "acouslic.csv").read_text(encoding="utf-8") == ACOUSLIC_REFERENCE
    manifest = read_manifest(out)
    assert manifest["splits/hc18.csv"]["source"].startswith("référence de l'équipe")


@pytest.mark.parametrize("change, message", [
    (("003_2HC.png,003,train", "003_2HC.png,003,test"), "plusieurs parties"),
    (("009_2HC.png,009,test\n", ""), "absent"),
    (("009_2HC.png,009,test", "009_2HC.png,009,validation"), "inconnues"),
])
def test_invalid_reference_split_is_refused(tmp_path, change, message):
    """Un découpage de référence incohérent arrête la construction, avant toute écriture."""
    script = load_script()
    catalog = yaml.safe_load((ROOT / "data" / "catalog.yaml").read_text(encoding="utf-8"))
    out = tmp_path / "data"
    write_references(out, hc18=HC18_REFERENCE.replace(*change))
    builder = script.Builder(catalog, script.Source("", tmp_path), tmp_path / "staging", data_dir=out)
    names = {line.split(",")[0] for line in HC18_REFERENCE.splitlines()[1:]}
    with pytest.raises(RuntimeError, match=message):
        builder.reference_split("hc18", "filename", names)
    assert not (tmp_path / "staging").exists()


def test_archives_are_read_partially(built):
    _, log = built
    zips = [(name, ranged) for name, ranged, _ in log if name.endswith(".zip")]
    assert zips and all(ranged for _, ranged in zips), "les .zip doivent être lus par requêtes Range"
    assert "test_set.zip" not in {name for name, _ in zips}, "archive inutile téléchargée"


def test_splits_are_grouped_by_patient(built):
    out, _ = built
    for name, key in (("hc18", "subject"), ("planes", "patient"), ("acouslic", "subject")):
        rows = read_csv(out / "splits" / f"{name}.csv")
        splits_of: dict[str, set] = {}
        for row in rows:
            if row["split"] != "exclue":
                splits_of.setdefault(row[key], set()).add(row["split"])
        assert all(len(s) == 1 for s in splits_of.values()), f"{name} : une patiente dans plusieurs parties"
        assert {row["split"] for row in rows} - {"exclue"} == {"train", "val", "test"}
    planes = read_csv(out / "splits" / "planes.csv")
    assert {r["split"] for r in planes if int(r["patient"]) >= 8} == {"test"}  # test officiel conservé
    assert len(planes) == 12 * 6


def test_sample_comes_from_held_out_data(built):
    out, _ = built
    manifest = read_manifest(out)
    split_of = {r["filename"]: r["split"] for r in read_csv(out / "splits" / "hc18.csv")}
    hc18 = [r for p, r in manifest.items() if p.startswith("sample/hc18/") and r["kind"] == "image"]
    assert hc18 and all(split_of[Path(r["path"]).name] == "test" for r in hc18)
    assert b"\r\n" in (out / "metadata" / "hc18" / "training_set_pixel_size_and_HC.csv").read_bytes()
    assert all(f"sample/hc18/{Path(r['path']).stem}_Annotation.png" in manifest for r in hc18)
    assert all(float(r["pixel_size_mm"]) > 0 and float(r["hc_mm"]) > 0 for r in hc18)
    planes = [r for p, r in manifest.items() if p.startswith("sample/planes/")]
    assert sorted(r["label"] for r in planes) == sorted(PLANES)
    assert all(int(r["patient"]) >= 8 and r["split"] == "test" for r in planes)
    africa = [r for p, r in manifest.items() if p.startswith("sample/africa/")]
    assert sorted(r["label"] for r in africa) == sorted(PLANES[:4])
