"""Règles du projet FetoVision, vérifiées à chaque pull request (et par `python -m pytest -q`).

1. Git ne contient ni poids de modèles, ni images médicales, ni bases locales, ni secrets,
   ni archives de données, ni fichiers volumineux (données de santé : loi 09-08, CNDP).
2. Les notebooks sont enregistrés sans sorties (pas d'images ni de résultats dans Git).
3. Décision 0001 « from scratch » : le code et les configurations ne chargent aucun poids
   pré-entraîné. C'est le complément statique du garde-fou `fetovision_ai.guard`, qui ne
   bloque qu'à l'exécution (voir docs/decisions/0001-from-scratch.md).
4. Le dossier data/ ne contient que le catalogue des jeux et les fichiers produits par
   scripts/build_data_sample.py, tous décrits dans data/MANIFEST.csv (origine, licence, MD5).
5. Les dépendances verrouillées (requirements/lock-*.txt, images Docker) couvrent bien les
   dépendances déclarées dans requirements/*.in.

Ces tests n'utilisent que la bibliothèque standard, pytest, PyYAML et packaging : quelques
secondes, sans PyTorch ni téléchargement.
"""
from __future__ import annotations

import ast
import csv
import hashlib
import json
import re
import subprocess
from functools import lru_cache
from pathlib import Path

import pytest
import yaml
from packaging.requirements import Requirement

ROOT = Path(__file__).resolve().parents[1]

# ---------------------------------------------------------------------------
# Ce que Git ne doit jamais contenir
# ---------------------------------------------------------------------------
MAX_FILE_BYTES = 1024 * 1024  # 1 Mo : au-delà, stockage hors Git (DVC, drive de l'équipe)
METADATA_MAX_BYTES = 3 * 1024 * 1024
LARGE_FILES_ALLOWED: set[str] = set()  # ex. un rapport PDF final, à ajouter explicitement

WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".onnx.data", ".engine", ".tflite",
                   ".h5", ".hdf5", ".keras", ".pb", ".pkl", ".pickle", ".joblib", ".npy", ".npz",
                   ".msgpack", ".mlmodel", ".torchscript", ".bin", ".gguf")
MEDICAL_SUFFIXES = (".dcm", ".dicom", ".nii", ".nii.gz", ".mha", ".mhd", ".nrrd", ".img", ".hdr", ".raw")
IMAGE_SUFFIXES = (".png", ".jpg", ".jpeg", ".bmp", ".tif", ".tiff", ".gif", ".webp")
IMAGES_ALLOWED_UNDER = ("docs/", "frontend/", "data/sample/")  # schémas, icônes, échantillon (voir règle 4)
DATABASE_SUFFIXES = (".db", ".sqlite", ".sqlite3", ".db-journal", ".db-wal", ".db-shm")
ARCHIVE_SUFFIXES = (".zip", ".tar", ".gz", ".tgz", ".xz", ".bz2", ".7z", ".rar")
SECRET_SUFFIXES = (".pem", ".key", ".p12", ".pfx", ".jks", ".keystore")
SECRET_NAMES = {"id_rsa", "id_ecdsa", "id_ed25519", "kaggle.json", "credentials.json", "service-account.json"}
# Dossiers de travail locaux : seuls les README, .gitkeep, .gitignore et pointeurs DVC y sont versionnés
LOCAL_ONLY_DIRS = ("data/", "models/", "mlruns/", "mlartifacts/", "logs/", "uploads/", "reports/")
# Exception pour data/ : le catalogue et les fichiers produits par scripts/build_data_sample.py
DATA_VERSIONED_FILES = {"data/catalog.yaml", "data/MANIFEST.csv"}
DATA_GENERATED_DIRS = ("data/metadata/", "data/splits/", "data/sample/")


@lru_cache(maxsize=1)
def tracked_files() -> tuple[str, ...]:
    try:
        out = subprocess.run(["git", "ls-files", "-z"], cwd=ROOT, capture_output=True, check=True).stdout
    except (OSError, subprocess.CalledProcessError):
        pytest.skip("dépôt Git introuvable : règles sur les fichiers non vérifiées ici (la CI les vérifie)")
    return tuple(p for p in out.decode("utf-8").split("\0") if p and (ROOT / p).is_file())


def _name(path: str) -> str:
    return path.rsplit("/", 1)[-1].lower()


def is_weight_file(path: str) -> bool:
    return _name(path).endswith(WEIGHT_SUFFIXES)


def is_medical_or_raw_image(path: str) -> bool:
    name = _name(path)
    if name.endswith(MEDICAL_SUFFIXES):
        return True
    return name.endswith(IMAGE_SUFFIXES) and not path.startswith(IMAGES_ALLOWED_UNDER)


def is_local_database(path: str) -> bool:
    return _name(path).endswith(DATABASE_SUFFIXES)


def is_secret_file(path: str) -> bool:
    name = _name(path)
    if name == ".env" or (name.startswith(".env.") and name != ".env.example"):
        return True
    return name in SECRET_NAMES or name.endswith(SECRET_SUFFIXES)


def is_archive(path: str) -> bool:
    return _name(path).endswith(ARCHIVE_SUFFIXES)


def is_in_local_only_dir(path: str) -> bool:
    if not path.startswith(LOCAL_ONLY_DIRS):
        return False
    if path in DATA_VERSIONED_FILES or path.startswith(DATA_GENERATED_DIRS):
        return False  # contrôlés par test_data_folder_matches_manifest
    name = _name(path)
    return not (name in {"readme.md", ".gitkeep", ".gitignore"} or name.endswith(".dvc"))


FILE_RULES = {
    "poids-de-modeles": (is_weight_file, "poids ou checkpoints de modèles (.pt, .onnx, .safetensors...)"),
    "images-medicales": (is_medical_or_raw_image,
                         "images médicales ou échographies (DICOM, NIfTI, PNG/JPG hors docs/ et frontend/)"),
    "bases-locales": (is_local_database, "bases de données locales (.db, .sqlite)"),
    "secrets": (is_secret_file, "fichiers de secrets (.env, clés privées, identifiants)"),
    "archives": (is_archive, "archives (jeux de données compressés)"),
    "dossiers-locaux": (is_in_local_only_dir,
                        "fichiers dans data/, models/, mlruns/, logs/... (hors README, .gitkeep, .dvc "
                        "et données produites par scripts/build_data_sample.py)"),
}


@pytest.mark.parametrize("rule", list(FILE_RULES))
def test_git_does_not_contain_forbidden_files(rule):
    predicate, label = FILE_RULES[rule]
    offenders = sorted(p for p in tracked_files() if predicate(p))
    assert not offenders, (
        f"Interdit dans Git : {label}.\n  " + "\n  ".join(offenders)
        + "\nRetirer de l'index : git rm --cached <fichier>, puis compléter .gitignore. Poids et données "
        "se partagent hors Git (DVC, drive de l'équipe). Images réelles : anonymisation + accord écrit (CNDP).")


def size_limit(path: str) -> int:
    """Métadonnées officielles et découpages listés dans data/MANIFEST.csv : jusqu'à 3 Mo."""
    if path.startswith(("data/metadata/", "data/splits/")) and path.removeprefix("data/") in manifest():
        return METADATA_MAX_BYTES
    return MAX_FILE_BYTES


def test_no_large_files_in_git():
    offenders = sorted(f"{p} ({(ROOT / p).stat().st_size / 1e6:.1f} Mo)" for p in tracked_files()
                       if p not in LARGE_FILES_ALLOWED and (ROOT / p).stat().st_size > size_limit(p))
    assert not offenders, (
        f"Fichiers de plus de {MAX_FILE_BYTES // 1024} Ko dans Git :\n  " + "\n  ".join(offenders)
        + "\nLes stocker hors Git (DVC) ou, si c'est justifié, les ajouter à LARGE_FILES_ALLOWED.")


def test_notebooks_are_saved_without_outputs():
    dirty = []
    for path in (p for p in tracked_files() if p.endswith(".ipynb")):
        cells = json.loads((ROOT / path).read_text(encoding="utf-8")).get("cells", [])
        for i, cell in enumerate(cells, start=1):
            if cell.get("cell_type") == "code" and (cell.get("outputs") or cell.get("execution_count") is not None):
                dirty.append(f"{path} (cellule {i})")
                break
    assert not dirty, (
        "Notebooks enregistrés avec leurs sorties (images, résultats) :\n  " + "\n  ".join(dirty)
        + "\nDans Jupyter : Edit > Clear Outputs of All Cells, ou "
        "jupyter nbconvert --clear-output --inplace <notebook>.")


# ---------------------------------------------------------------------------
# Décision 0001 : aucun poids pré-entraîné (analyse statique)
# ---------------------------------------------------------------------------
# Fichiers qui appellent volontairement ces fonctions pour vérifier que le garde-fou les bloque
PRETRAINED_CHECK_EXEMPT = {
    "ai/tests/test_guard_and_models.py": "teste le garde-fou",
    "scripts/check_env.py": "teste le garde-fou sur la machine de chaque membre",
    "tests/test_project_rules.py": "contient les exemples interdits qui testent cette règle",
}
PRETRAINED_FLAGS = {"pretrained", "pretrained_backbone", "use_pretrained", "load_pretrained"}
WEIGHTS_KWARGS = {"weights_backbone", "encoder_weights", "pretrained_weights", "backbone_weights"}
LOADER_FUNCTIONS = {"from_pretrained", "load_state_dict_from_url", "hf_hub_download", "snapshot_download",
                    "get_weight", "get_model_weights"}
ULTRALYTICS_MODELS = {"YOLO", "YOLOWorld", "YOLOE", "RTDETR", "SAM", "FastSAM", "NAS"}
MODEL_WEIGHT_SUFFIXES = (".pt", ".pth", ".ckpt", ".safetensors", ".onnx", ".engine", ".tflite", ".h5", ".bin")
WEIGHTS_URL = re.compile(r"^https?://\S+\.(?:pt|pth|ckpt|safetensors|onnx|bin|h5|tflite)(?:\?\S*)?$", re.I)
NNUNET_PRETRAINED_FLAG = re.compile(r"(?<![\w-])--?pretrained_weights\b")
FIX_HINT = ("Construire le modèle sans poids : weights=None, pretrained=False, YOLO('xxx.yaml'). "
            "Voir docs/decisions/0001-from-scratch.md.")


def _dotted(node: ast.AST) -> str:
    if isinstance(node, ast.Name):
        return node.id
    if isinstance(node, ast.Attribute):
        return f"{_dotted(node.value)}.{node.attr}"
    if isinstance(node, ast.Call):
        return _dotted(node.func)
    return ""


def _is_off(node: ast.AST) -> bool:
    """Valeur explicitement « sans poids » : None ou False."""
    return isinstance(node, ast.Constant) and node.value in (None, False)


def _looks_like_weights_enum(node: ast.AST) -> bool:
    """weights="IMAGENET1K_V1", "DEFAULT", ResNet18_Weights.DEFAULT, models.ResNet50_Weights.IMAGENET1K_V2..."""
    if isinstance(node, ast.Constant):
        return isinstance(node.value, str) and node.value.strip().lower() not in {"", "none", "random"}
    dotted = _dotted(node)
    return "Weights" in dotted or dotted.endswith((".DEFAULT", ".IMAGENET1K_V1", ".IMAGENET1K_V2"))


def pretrained_violations(source: str, filename: str = "<code>") -> list[str]:
    """Liste les usages de poids pré-entraînés trouvés dans du code Python (« fichier:ligne : motif »)."""
    found = []

    def report(node: ast.AST, reason: str) -> None:
        found.append(f"{filename}:{getattr(node, 'lineno', '?')} : {reason}")

    for node in ast.walk(ast.parse(source, filename=filename)):
        if isinstance(node, ast.Constant) and isinstance(node.value, str):
            if WEIGHTS_URL.match(node.value.strip()):
                report(node, f"URL de poids « {node.value.strip()} »")
            elif NNUNET_PRETRAINED_FLAG.search(node.value):
                report(node, "option nnU-Net -pretrained_weights")
        if not isinstance(node, ast.Call):
            continue
        func = _dotted(node.func)
        short = func.rsplit(".", 1)[-1]
        if short in LOADER_FUNCTIONS:
            report(node, f"appel à {short}()")
        if short == "load" and func.rsplit(".", 2)[-2:-1] == ["hub"]:
            report(node, "appel à torch.hub.load()")
        if short in ULTRALYTICS_MODELS and node.args and isinstance(node.args[0], ast.Constant) \
                and isinstance(node.args[0].value, str) and node.args[0].value.lower().endswith(MODEL_WEIGHT_SUFFIXES):
            report(node, f"{short}('{node.args[0].value}') charge des poids (utiliser un fichier .yaml)")
        for kw in node.keywords:
            if kw.arg in PRETRAINED_FLAGS and not _is_off(kw.value):
                report(kw.value, f"{kw.arg}={ast.unparse(kw.value)}")
            elif kw.arg in WEIGHTS_KWARGS and not _is_off(kw.value):
                report(kw.value, f"{kw.arg}={ast.unparse(kw.value)}")
            elif kw.arg == "weights" and _looks_like_weights_enum(kw.value):
                report(kw.value, f"weights={ast.unparse(kw.value)}")
    return found


def _notebook_code(path: Path) -> str:
    lines = []
    for cell in json.loads(path.read_text(encoding="utf-8")).get("cells", []):
        if cell.get("cell_type") == "code":
            source = "".join(cell.get("source", []))
            # commandes magiques (%matplotlib, !pip...) : pas du Python
            lines += [line for line in source.splitlines() if not line.lstrip().startswith(("%", "!"))]
    return "\n".join(lines)


def _enables_weights(value: object) -> bool:
    """`pretrained: true` ou un nom/chemin de poids ; les listes de poids de classes ne comptent pas."""
    if value is True:
        return True
    return isinstance(value, str) and value.strip().lower() not in {"", "none", "null", "false", "random"}


def config_violations(config: object, filename: str, prefix: str = "") -> list[str]:
    """Clés de configuration YAML qui réactiveraient des poids pré-entraînés."""
    found = []
    if isinstance(config, dict):
        for key, value in config.items():
            name, path = str(key).lower(), f"{prefix}{key}"
            if name in PRETRAINED_FLAGS | WEIGHTS_KWARGS | {"weights"} and _enables_weights(value):
                found.append(f"{filename} : {path}: {value}")
            elif name == "arch" and isinstance(value, str) and value.lower().endswith(MODEL_WEIGHT_SUFFIXES):
                found.append(f"{filename} : {path}: {value} (fichier de poids, pas d'architecture .yaml)")
            found += config_violations(value, filename, f"{path}.")
    elif isinstance(config, list):
        for item in config:
            found += config_violations(item, filename, prefix)
    return found


def test_code_does_not_load_pretrained_weights():
    found = []
    for path in tracked_files():
        if path in PRETRAINED_CHECK_EXEMPT:
            continue
        if path.endswith(".py"):
            found += pretrained_violations((ROOT / path).read_text(encoding="utf-8"), path)
        elif path.endswith(".ipynb"):
            found += pretrained_violations(_notebook_code(ROOT / path), path)
        elif path.endswith((".sh", ".bat", ".ps1")):
            text = (ROOT / path).read_text(encoding="utf-8", errors="replace")
            found += [f"{path} : option nnU-Net -pretrained_weights" for _ in NNUNET_PRETRAINED_FLAG.finditer(text)]
    assert not found, "Poids pré-entraînés détectés :\n  " + "\n  ".join(found) + "\n" + FIX_HINT


def test_training_configs_do_not_enable_pretrained_weights():
    configs = [p for p in tracked_files() if p.startswith("ai/") and p.endswith((".yaml", ".yml"))]
    assert configs, "aucune configuration trouvée dans ai/configs"
    found = []
    for path in configs:
        found += config_violations(yaml.safe_load((ROOT / path).read_text(encoding="utf-8")), path)
    assert not found, "Configurations incompatibles avec la règle from scratch :\n  " + "\n  ".join(found)


# La règle elle-même est testée : elle doit attraper les cas interdits sans gêner le code légitime.
@pytest.mark.parametrize("snippet", [
    'torchvision.models.resnet18(weights="IMAGENET1K_V1")',
    "models.efficientnet_b0(weights=EfficientNet_B0_Weights.DEFAULT)",
    "torchvision.models.detection.fasterrcnn_resnet50_fpn(weights_backbone=ResNet50_Weights.DEFAULT)",
    'timm.create_model("convnext_tiny", pretrained=True)',
    'smp.Unet("resnet34", encoder_weights="imagenet")',
    'AutoModel.from_pretrained("microsoft/rad-dino")',
    'torch.hub.load("facebookresearch/dinov2", "dinov2_vits14")',
    'torch.hub.load_state_dict_from_url("https://download.pytorch.org/models/resnet18-f37072fd.pth")',
    'hf_hub_download("org/model", "model.safetensors")',
    'YOLO("yolo26n.pt")',
    'model.train(data="data.yaml", pretrained="yolo26n.pt")',
    'URL = "https://example.org/checkpoints/sam_vit_b_01ec64.pth"',
    'subprocess.run(["nnUNetv2_train", "501", "2d", "0", "-pretrained_weights", "ckpt.pth"])',
])
def test_pretrained_rule_catches_forbidden_patterns(snippet):
    assert pretrained_violations(snippet), f"la règle aurait dû signaler : {snippet}"


@pytest.mark.parametrize("snippet", [
    "torchvision.models.resnet18(weights=None, num_classes=6)",
    'timm.create_model("convnext_tiny", pretrained=False)',
    'YOLO("yolo26n.yaml")',
    'model.train(data="data.yaml", pretrained=False)',
    "np.average(values, weights=sample_weights)",
    "nn.CrossEntropyLoss(weight=weights)",
    'torch.load(out_dir / "best.pt", map_location="cpu", weights_only=True)',
    'torch.save(state, out_dir / "best.pt")',
])
def test_pretrained_rule_accepts_from_scratch_code(snippet):
    assert pretrained_violations(snippet) == []


def test_config_rule():
    assert config_violations({"model": {"arch": "yolo26n.pt"}}, "cfg.yaml")
    assert config_violations({"model": {"name": "resnet18", "pretrained": True}}, "cfg.yaml")
    assert config_violations({"model": {"encoder_weights": "imagenet"}}, "cfg.yaml")
    assert not config_violations({"model": {"arch": "yolo26n.yaml", "pretrained": False}}, "cfg.yaml")
    assert not config_violations({"data": {"balance": "class_weights"}, "weights": None}, "cfg.yaml")
    assert not config_violations({"loss": {"weights": [1.0, 2.5, 1.0]}}, "cfg.yaml")


def test_file_rules():
    assert is_weight_file("models/hc18/unet-20261007/best.pt") and is_weight_file("export/planes.onnx")
    assert is_medical_or_raw_image("ai/notebooks/patiente_042.dcm")
    assert is_medical_or_raw_image("ai/notebooks/echo_tete.png")
    assert not is_medical_or_raw_image("docs/architecture.png")
    assert not is_medical_or_raw_image("frontend/public/favicon.svg")
    assert is_secret_file(".env") and is_secret_file("backend/.env.local") and not is_secret_file(".env.example")
    assert is_local_database("data/fetovision.db")
    assert is_in_local_only_dir("data/raw/hc18/000_HC.png") and not is_in_local_only_dir("data/README.md")
    assert not is_in_local_only_dir("data/processed/masks.dvc")
    assert is_in_local_only_dir("data/fetovision.csv") and is_in_local_only_dir("data/processed/x.csv")
    assert not is_in_local_only_dir("data/sample/hc18/010_HC.png") and not is_in_local_only_dir("data/catalog.yaml")
    assert not is_medical_or_raw_image("data/sample/hc18/010_HC.png")
    assert is_medical_or_raw_image("data/raw/hc18/010_HC.png") and is_medical_or_raw_image("data/sample/x.dcm")
    assert is_archive("data_backup.zip")


# ---------------------------------------------------------------------------
# Règle 4 : data/ = catalogue + fichiers produits par scripts/build_data_sample.py
# ---------------------------------------------------------------------------
DATA = ROOT / "data"
DATASET_STATUSES = {"utilisé", "à la demande", "prévu", "écarté"}
REDISTRIBUTABLE = {"CC BY 4.0"}  # licences acceptées pour les images de data/sample/
MD5 = re.compile(r"^[0-9a-f]{32}$")
REGENERATE = "Régénérer avec : python scripts/build_data_sample.py (ou le workflow GitHub « Données »)."


@lru_cache(maxsize=1)
def catalog() -> dict:
    return yaml.safe_load((DATA / "catalog.yaml").read_text(encoding="utf-8"))


@lru_cache(maxsize=1)
def manifest() -> dict[str, dict]:
    path = DATA / "MANIFEST.csv"
    if not path.exists():
        return {}
    with open(path, encoding="utf-8", newline="") as f:
        return {row["path"]: row for row in csv.DictReader(f)}


def test_data_catalog_is_complete():
    datasets = catalog()["datasets"]
    problems = []
    for key, spec in datasets.items():
        missing = [f for f in ("title", "status", "license", "citation") if not spec.get(f)]
        if missing:
            problems.append(f"{key} : champs manquants {missing}")
        if spec.get("status") not in DATASET_STATUSES:
            problems.append(f"{key} : statut « {spec.get('status')} » (attendu : {sorted(DATASET_STATUSES)})")
        if not (spec.get("doi") or spec.get("url")):
            problems.append(f"{key} : ni DOI ni URL")
        if spec.get("status") in {"utilisé", "à la demande"} and not spec.get("files"):
            problems.append(f"{key} : jeu {spec['status']} sans fichiers à télécharger")
        for name, md5 in (spec.get("files") or {}).items():
            if not MD5.match(str(md5)):
                problems.append(f"{key} : MD5 invalide pour {name}")
        if spec.get("files") and not (spec.get("zenodo_record") and spec.get("dest")):
            problems.append(f"{key} : fichiers sans zenodo_record ni dest")
    for part in ("metadata", "splits", "sample"):
        for key in catalog()["versioned"][part]:
            if key not in datasets and key not in {"seed", "max_file_kb", "max_total_mb"}:
                problems.append(f"versioned.{part}.{key} : jeu absent du catalogue")
    for key, config in catalog()["versioned"]["splits"].items():
        if not (ROOT / config).is_file():
            problems.append(f"versioned.splits.{key} : configuration {config} introuvable")
    for key in catalog()["versioned"]["sample"]:
        if key in datasets and datasets[key]["license"] not in REDISTRIBUTABLE:
            problems.append(f"versioned.sample.{key} : licence {datasets[key]['license']} non redistribuable")
    assert not problems, "data/catalog.yaml :\n  " + "\n  ".join(problems)


def test_prepared_datasets_are_described():
    """Jeux préparés par l'équipe (Drive) : origine connue, découpage versionné, fichiers vérifiables."""
    prepared = catalog().get("prepared") or {}
    datasets = catalog()["datasets"]
    problems = []
    if prepared and "{id}" not in str(prepared.get("drive_url", "")):
        problems.append("prepared.drive_url doit contenir {id}")
    for key, spec in (prepared.get("datasets") or {}).items():
        missing = [f for f in ("title", "from", "version", "content", "dest", "split", "files") if not spec.get(f)]
        if missing:
            problems.append(f"prepared.{key} : champs manquants {missing}")
        if key in datasets:
            problems.append(f"prepared.{key} : même nom qu'un jeu public")
        if spec.get("from") not in datasets:
            problems.append(f"prepared.{key} : jeu d'origine « {spec.get('from')} » absent du catalogue")
        if spec.get("split") and not (ROOT / spec["split"]).is_file():
            problems.append(f"prepared.{key} : découpage {spec['split']} introuvable")
        for name, info in (spec.get("files") or {}).items():
            if not re.fullmatch(r"[\w-]{20,}", str(info.get("drive_id", ""))):
                problems.append(f"prepared.{key} : identifiant Drive invalide pour {name}")
            if not int(info.get("bytes") or 0) > 0:
                problems.append(f"prepared.{key} : taille manquante pour {name}")
            if info.get("md5") and not MD5.match(str(info["md5"])):
                problems.append(f"prepared.{key} : MD5 invalide pour {name}")
    assert not problems, "data/catalog.yaml (prepared) :\n  " + "\n  ".join(problems)


def test_data_readme_cites_every_dataset():
    readme = (DATA / "README.md").read_text(encoding="utf-8")
    missing = [key for key, spec in catalog()["datasets"].items()
               if (spec.get("doi") or spec.get("url")) not in readme]
    assert not missing, (f"data/README.md ne cite pas {missing} (DOI ou URL du catalogue) : "
                         "mettre à jour le README avec le catalogue")


def test_data_folder_matches_manifest():
    """Chaque fichier de data/metadata, data/splits et data/sample est décrit et intact."""
    entries = manifest()
    assert entries, "data/MANIFEST.csv absent ou vide. " + REGENERATE
    tracked = {p.removeprefix("data/") for p in tracked_files() if p.startswith(DATA_GENERATED_DIRS)}
    datasets = catalog()["datasets"]
    problems = [f"{p} : absent du manifeste" for p in sorted(tracked - set(entries))]
    problems += [f"{p} : listé mais absent de Git" for p in sorted(set(entries) - tracked)]
    for path, row in sorted(entries.items()):
        file = DATA / path
        if path not in tracked or not file.is_file():
            continue
        data = file.read_bytes()
        if hashlib.md5(data, usedforsecurity=False).hexdigest() != row["md5"] or len(data) != int(row["bytes"]):
            problems.append(f"{path} : modifié à la main (MD5 ou taille différents du manifeste)")
        spec = datasets.get(row["dataset"])
        if spec is None:
            problems.append(f"{path} : jeu « {row['dataset']} » absent du catalogue")
        elif row["license"] != spec["license"]:
            problems.append(f"{path} : licence {row['license']} au lieu de {spec['license']}")
        if path.startswith("sample/") and row["license"] not in REDISTRIBUTABLE:
            problems.append(f"{path} : licence {row['license']} non redistribuable")
        if not path.startswith("sample/") and path.lower().endswith(IMAGE_SUFFIXES):
            problems.append(f"{path} : image hors de data/sample/")
    assert not problems, "data/ ne correspond pas à data/MANIFEST.csv :\n  " + "\n  ".join(problems) + "\n" + REGENERATE


def test_data_sample_stays_small():
    limits = catalog()["versioned"]["sample"]
    sample = {p: int(r["bytes"]) for p, r in manifest().items() if p.startswith("sample/")}
    too_big = sorted(p for p, size in sample.items() if size > int(limits["max_file_kb"]) * 1024)
    assert not too_big, f"Images de l'échantillon au-delà de {limits['max_file_kb']} Ko : {too_big}"
    total = sum(sample.values())
    assert total <= float(limits["max_total_mb"]) * 1e6, \
        f"Échantillon de {total / 1e6:.1f} Mo (maximum {limits['max_total_mb']} Mo)"


# ---------------------------------------------------------------------------
# Règle 5 : les verrous couvrent les dépendances déclarées
# ---------------------------------------------------------------------------
PIN = re.compile(r"^([A-Za-z0-9][\w.-]*)==(\S+)", re.M)
INSTALLED_BY_SETUP = {"torch", "torchvision"}  # variante CUDA choisie par le setup, hors verrous
LOCKS = {
    "requirements/lock-linux.txt": ["requirements/ai.in", "requirements/backend.in", "requirements/frontend.in"],
    "requirements/lock-windows.txt": ["requirements/ai.in", "requirements/backend.in", "requirements/frontend.in"],
    "backend/requirements.txt": ["requirements/docker.in"],
    "frontend/requirements.txt": ["requirements/frontend.in"],
}


def _normalize(name: str) -> str:
    return re.sub(r"[-_.]+", "-", name).lower()


def pins(path: str) -> dict[str, str]:
    return {_normalize(n): v for n, v in PIN.findall((ROOT / path).read_text(encoding="utf-8"))}


def requirements(path: str) -> list[Requirement]:
    found = []
    for line in (ROOT / path).read_text(encoding="utf-8").splitlines():
        line = line.split("#", 1)[0].strip()
        if line.startswith("-r "):
            found += requirements(str(Path(path).parent / line[3:].strip()))
        elif line:
            found.append(Requirement(line))
    return found


@pytest.mark.parametrize("lock", list(LOCKS))
def test_locks_cover_declared_dependencies(lock):
    pinned = pins(lock)
    problems = []
    for source in LOCKS[lock]:
        for req in requirements(source):
            name = _normalize(req.name)
            if name in INSTALLED_BY_SETUP:
                continue
            if name not in pinned:
                problems.append(f"{req} ({source}) : absent")
            elif not req.specifier.contains(pinned[name], prereleases=True):
                problems.append(f"{req} ({source}) : verrouillé en {pinned[name]}")
    excluded = sorted(n for n in pinned if n in INSTALLED_BY_SETUP or n.startswith(("nvidia-", "cuda-")))
    problems += [f"{n} : ne doit pas être verrouillé (installé par le setup)" for n in excluded]
    assert not problems, (f"{lock} n'est pas à jour :\n  " + "\n  ".join(problems)
                          + "\nRégénérer avec : python scripts/update_locks.py")


@pytest.mark.parametrize("image_lock", ["backend/requirements.txt", "frontend/requirements.txt"])
def test_docker_images_use_the_tested_versions(image_lock):
    """Les images Docker installent les mêmes versions que la CI (requirements/lock-linux.txt)."""
    dev = pins("requirements/lock-linux.txt")
    different = sorted(f"{n}=={v} (CI : {dev[n]})" for n, v in pins(image_lock).items() if n in dev and dev[n] != v)
    assert not different, f"{image_lock} diffère du verrou de la CI :\n  " + "\n  ".join(different) + \
        "\nRégénérer avec : python scripts/update_locks.py"
