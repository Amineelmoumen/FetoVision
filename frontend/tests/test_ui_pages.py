"""Pages de l'interface Streamlit, jouées comme par un praticien (AppTest) contre l'API en mémoire."""
from __future__ import annotations

import csv
from datetime import date, timedelta
from pathlib import Path

import cv2
import httpx
import numpy as np
from streamlit.testing.v1 import AppTest

from app.config import settings
from fetovision_ui import session

FRONTEND = Path(__file__).resolve().parents[1]


def texts(at: AppTest, kind: str) -> list[str]:
    return [element.value for element in getattr(at, kind)]


def by_label(elements, label: str):
    """Le widget dont l'étiquette est `label` (exactement un)."""
    found = [e for e in elements if e.label == label]
    assert len(found) == 1, f"{label!r} parmi {[e.label for e in elements]}"
    return found[0]


PATIENTES = "views/patientes.py"


def test_new_patient_opens_her_file(ui, api):
    at = ui(PATIENTES)
    assert texts(at, "title") == ["Patientes"]
    assert "Aucune patiente" in texts(at, "info")[0]
    assert any("API connectée (sqlite)" in c for c in texts(at, "caption"))
    assert any("Aide à la décision" in c for c in texts(at, "caption"))

    by_label(at.text_input, "Code patiente").input("P-0007")
    by_label(at.button, "Ajouter la patiente").click().run()
    assert not at.exception
    assert texts(at, "title") == ["P-0007"] and at.query_params["id"] == str(api.list_patients()[0]["id"])
    assert texts(at, "success") == ["Dossier P-0007 créé."]


def test_patient_code_is_required(ui, api):
    at = ui(PATIENTES)
    by_label(at.button, "Ajouter la patiente").click().run()
    assert texts(at, "error") == ["Le code patiente est obligatoire."]
    assert api.list_patients() == []


def test_duplicate_code_shows_the_api_message(ui, api):
    api.create_patient("P-0001")
    at = ui(PATIENTES)
    by_label(at.text_input, "Code patiente").input("P-0001")
    by_label(at.button, "Ajouter la patiente").click().run()
    assert any("P-0001 existe déjà" in e for e in texts(at, "error"))


def test_patient_list(ui, api):
    api.create_patient("P-0001", date(2026, 1, 1))
    api.create_patient("P-0002")
    table = ui(PATIENTES).dataframe[0].value
    assert sorted(table["Code"]) == ["P-0001", "P-0002"]
    assert "01/01/2026" in list(table["Dernières règles"])


def test_patient_search(ui, api):
    api.create_patient("P-0001")
    api.create_patient("B-0002")
    at = ui(PATIENTES)
    by_label(at.text_input, "Rechercher").input("p-00").run()
    assert list(at.dataframe[0].value["Code"]) == ["P-0001"]
    by_label(at.text_input, "Rechercher").input("X").run()
    assert any("Aucune patiente dont le code contient « X »" in i for i in texts(at, "info"))


def test_patient_file_with_exams_and_growth(ui, api):
    exam_day = date.today()
    patient = api.create_patient("P-0003", exam_day - timedelta(weeks=30))
    api.create_exam(patient["id"], exam_day, [{"kind": "hc", "value_mm": 280.0}, {"kind": "ac", "value_mm": 260.0},
                                               {"kind": "fl", "value_mm": 57.0}])
    at = ui("views/dossier.py", id=str(patient["id"]))
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["Terme aujourd'hui"] == "30 SA + 0 j" and metrics["Examens"] == "1"
    assert metrics["Dernier EPF"].endswith(" g")
    markdown = "\n".join(texts(at, "markdown"))
    assert "Examen du" in markdown and "30 SA + 0 j" in markdown
    assert "PC **280,0 mm**" in markdown and "LF **57,0 mm**" in markdown and "BIP **—**" in markdown
    assert "EPF **" in markdown and "Croissance dans les normes" in markdown
    assert len(at.get("vega_lite_chart")) == 1


def test_new_exam_is_saved_and_invalid_values_are_refused(ui, api):
    patient = api.create_patient("P-0004", date.today() - timedelta(weeks=22))
    at = ui("views/dossier.py", id=str(patient["id"]))
    by_label(at.text_input, "PC (mm)").input("abc")
    by_label(at.button, "Enregistrer l'examen").click().run()
    assert any("n'est pas une mesure en mm valide" in e for e in texts(at, "error"))
    assert api.list_exams(patient["id"]) == []

    by_label(at.text_input, "PC (mm)").input("201,5")
    by_label(at.text_input, "LF (mm)").input("39.8")
    by_label(at.button, "Enregistrer l'examen").click().run()
    assert not at.exception
    (exam,) = api.list_exams(patient["id"])
    assert {m["kind"]: m["value_mm"] for m in exam["measurements"]} == {"hc": 201.5, "fl": 39.8}
    assert "Examen enregistré." in texts(at, "success")


def test_exam_and_patient_deletion_ask_for_confirmation(ui, api):
    patient = api.create_patient("P-0006")
    exam = api.create_exam(patient["id"], date.today(), [{"kind": "hc", "value_mm": 250.0}])
    at = ui("views/dossier.py", id=str(patient["id"]))
    by_label(at.button, "Supprimer").click().run()
    assert any("Supprimer l'examen du" in w for w in texts(at, "warning"))
    by_label(at.button, "Annuler").click().run()
    assert [e["id"] for e in api.list_exams(patient["id"])] == [exam["id"]]
    by_label(at.button, "Supprimer").click().run()
    by_label(at.button, "Supprimer l'examen").click().run()
    assert api.list_exams(patient["id"]) == [] and "Examen supprimé." in texts(at, "success")

    by_label(at.button, "Supprimer la patiente").click().run()
    by_label(at.button, "Supprimer définitivement").click().run()
    assert not at.exception and texts(at, "title") == ["Patientes"]
    assert "Dossier P-0006 supprimé." in texts(at, "success") and api.list_patients() == []


def test_patient_file_opens_the_analysis_for_this_patient(ui, api):
    patient = api.create_patient("P-0008")
    at = ui("views/dossier.py", id=str(patient["id"]))
    by_label(at.button, "Analyser une échographie").click().run()
    assert not at.exception
    assert texts(at, "title") == ["Analyser une échographie"] and at.query_params["patiente"] == str(patient["id"])


def test_patient_file_without_id_offers_a_choice(ui, api):
    api.create_patient("P-0005")
    at = ui("views/dossier.py")
    assert by_label(at.selectbox, "Patiente").options == ["P-0005"]
    by_label(at.selectbox, "Patiente").select_index(0).run()
    assert texts(at, "title") == ["P-0005"]


def test_deleted_patient_sends_back_to_the_list(ui, api):
    at = ui("views/dossier.py", id="999")
    assert texts(at, "title") == ["Patientes"]
    assert "Ce dossier n'existe plus." in texts(at, "warning")


def test_analysis_of_a_sample_image_without_models(ui, tmp_path):
    sample = tmp_path / "data" / "sample" / "hc18"
    sample.mkdir(parents=True)
    ok, png = cv2.imencode(".png", np.full((60, 80), 90, np.uint8))
    (sample / "010_HC.png").write_bytes(png.tobytes())
    with open(tmp_path / "data" / "MANIFEST.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "dataset", "kind", "source", "license", "md5", "bytes", "label", "pixel_size_mm",
                         "hc_mm", "patient", "split"])
        writer.writerow(["sample/hc18/010_HC.png", "hc18", "image", "training_set.zip:training_set/010_HC.png",
                         "CC BY 4.0", "", "", "Fetal brain", "0.1234", "175.3", "010", "test"])
    at = ui("views/analyse.py")
    by_label(at.segmented_control, "Source").set_value("Démonstration").run()
    assert "PC de référence 175,3 mm" in by_label(at.selectbox, "Image").value.title
    assert by_label(at.number_input, "Taille d'un pixel (mm)").value == 0.1234
    by_label(at.button, "Analyser l'image").click().run()
    assert not at.exception
    assert any("Aucun modèle ONNX" in w for w in texts(at, "warning"))
    by_label(at.button, "Recharger les modèles").click().run()
    assert any("Modèles chargés" in s for s in texts(at, "success"))


def test_login_is_required_when_auth_is_enabled(ui, api, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    at = ui()
    assert texts(at, "title") == ["FetoVision"]
    by_label(at.text_input, "E-mail").input("dr@emsi.ma")
    by_label(at.text_input, "Mot de passe").input("court")
    by_label(at.button, "Se connecter").click().run()
    assert texts(at, "error") == ["Renseignez l'e-mail et un mot de passe d'au moins 8 caractères."]

    by_label(at.text_input, "Mot de passe").input("motdepasse123")
    by_label(at.button, "Créer un compte").click().run()
    assert not at.exception and "Que voulez-vous faire ?" in texts(at, "subheader")  # accueil
    assert at.session_state[session.TOKEN_KEY]
    by_label(at.button, "Se déconnecter").click().run()
    assert texts(at, "title") == ["FetoVision"]


def test_unreachable_api():
    at = AppTest.from_file(str(FRONTEND / "streamlit_app.py"), default_timeout=30)
    at.session_state[session.HTTP_KEY] = httpx.Client(base_url="http://127.0.0.1:9", timeout=2)
    at.run()
    assert not at.exception
    assert any("API injoignable" in e for e in texts(at, "error"))


def write_sample(data: Path, rows: list[tuple[str, str, str, str]]) -> None:
    """Échantillon de démonstration miniature : (chemin, jeu, plan, taille du pixel)."""
    data.mkdir(parents=True, exist_ok=True)
    with open(data / "MANIFEST.csv", "w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(["path", "dataset", "kind", "source", "license", "md5", "bytes", "label", "pixel_size_mm",
                         "hc_mm", "patient", "split"])
        for path, dataset, label, px in rows:
            (data / path).parent.mkdir(parents=True, exist_ok=True)
            ok, png = cv2.imencode(".png", np.full((120, 160), 90, np.uint8))
            (data / path).write_bytes(png.tobytes())
            writer.writerow([path, dataset, "image", f"archive.zip:{path}", "CC BY 4.0", "", "", label, px, "",
                             "1", "test"])


def test_home_page_summarizes_and_leads_to_each_task(ui, api):
    patient = api.create_patient("P-0101", date.today() - timedelta(weeks=20))
    api.create_patient("P-0102")
    api.create_exam(patient["id"], date.today(), [{"kind": "hc", "value_mm": 175.0}])
    at = ui()
    assert texts(at, "title") == ["FetoVision"]
    metrics = {m.label: m.value for m in at.metric}
    assert metrics == {"Patientes": "2", "Examens enregistrés": "1", "Modèles d'IA prêts": "0 sur 4"}
    assert "M3 · Abdomen fœtal" in "\n".join(texts(at, "markdown"))

    by_label(at.button, "Créer un dossier").click().run()
    assert texts(at, "title") == ["Patientes"] and at.query_params["nouvelle"] == "1"
    assert at.expander[0].proto.expanded  # formulaire « Nouvelle patiente » ouvert

    at = ui()
    choice = by_label(at.selectbox, "Dossier")
    choice.select_index(choice.options.index("P-0101")).run()
    by_label(at.button, "Ouvrir le dossier").click().run()
    assert texts(at, "title") == ["P-0101"]

    at = ui()
    by_label(at.button, "Ouvrir l'analyse").click().run()
    assert texts(at, "title") == ["Analyser une échographie"]


def test_models_and_data_page(ui, tmp_path):
    data = tmp_path / "data"
    (data / "splits").mkdir(parents=True)
    (data / "catalog.yaml").write_text("""
datasets:
  hc18: {title: "HC18 - périmètre céphalique", status: utilisé, modules: [M2, M4], usage: tête, license: CC BY 4.0,
         size: 177 Mo}
  focus: {title: "FOCUS", status: prévu, modules: [extension], usage: cœur, license: à vérifier}
prepared:
  drive_folder: https://drive.google.com/drive/folders/dossier
  datasets:
    hc18_v2: {title: "HC18 préparé (V2)", from: hc18, version: V2, modules: [M2], content: masques pleins,
              files: {a.zip: {drive_id: x, bytes: 133106345}}}
""", encoding="utf-8")
    (data / "splits" / "hc18.csv").write_text("filename,subject,split\n000_HC.png,000,train\n000_2HC.png,000,train\n"
                                              "001_HC.png,001,test\n002_HC.png,002,exclue\n", encoding="utf-8")
    at = ui("views/modeles.py")
    assert texts(at, "title") == ["Modèles et données"]
    models = at.dataframe[0].value
    assert list(models["Fichier"]) == ["planes.onnx", "hc18_unet.onnx", "structures_unet.onnx", "abdomen_unet.onnx"]
    assert set(models["État"]) == {"à entraîner"}
    datasets = at.dataframe[1].value
    assert list(datasets["Jeu"]) == ["HC18 - périmètre céphalique", "HC18 préparé (V2)"]  # utilisés d'abord
    assert list(datasets["Taille"]) == ["177 Mo", "133 Mo"]
    by_label(at.segmented_control, "Jeux").set_value("Tous").run()
    assert "FOCUS" in list(at.dataframe[1].value["Jeu"])
    markdown = "\n".join(texts(at, "markdown"))
    assert "Entraînement : **2** (1 examen)" in markdown and "Exclues : **1**" in markdown
    assert any("dossier partagé du Drive" in c for c in texts(at, "caption"))


def test_abdomen_and_brain_structures_from_the_analysis_screen(ui, api, tmp_path, abdomen_and_structures_models):
    patient = api.create_patient("P-0200", date.today() - timedelta(weeks=24))
    write_sample(tmp_path / "data", [("sample/planes/abdomen.png", "planes", "Fetal abdomen", "0.28")])
    at = ui("views/analyse.py", patiente=str(patient["id"]))
    by_label(at.segmented_control, "Source").set_value("Démonstration").run()
    by_label(at.segmented_control, "Mesurer").set_value("abdomen").run()
    by_label(at.button, "Analyser l'image").click().run()
    assert not at.exception
    metrics = {m.label: m.value for m in at.metric}
    assert metrics["PA"].endswith(" mm") and metrics["AG (PA)"].endswith(" j")
    assert any("Coupe optimale" in m for m in texts(at, "markdown"))
    by_label(at.button, "Ajouter à son suivi").click().run()
    assert not at.exception and texts(at, "title") == ["P-0200"]
    (exam,) = api.list_exams(patient["id"])
    assert [(m["kind"], m["source"]) for m in exam["measurements"]] == [("ac", "ia")]

    at = ui("views/analyse.py")
    by_label(at.segmented_control, "Source").set_value("Démonstration").run()
    by_label(at.segmented_control, "Mesurer").set_value("tete").run()
    by_label(at.button, "Analyser l'image").click().run()
    markdown = "\n".join(texts(at, "markdown"))
    assert "Cerveau : visible" in markdown and "Ventricules latéraux : non visibles" in markdown
    assert any("Modèle de la tête absent" in w for w in texts(at, "warning"))
