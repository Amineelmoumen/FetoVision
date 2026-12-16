"""Pages de l'interface Streamlit, jouées comme par un praticien (AppTest) contre l'API en mémoire."""
from __future__ import annotations

import csv
from datetime import date, timedelta
from html import unescape
from pathlib import Path

import cv2
import httpx
import numpy as np
import pytest
from streamlit.testing.v1 import AppTest

from app.config import settings
from app.database import SessionLocal
from app.models import User
from app.security import hash_password
from fetovision_ui import session

FRONTEND = Path(__file__).resolve().parents[1]
PATIENTES, DOSSIER, ANALYSE = "views/patientes.py", "views/dossier.py", "views/analyse.py"


def texts(at: AppTest, kind: str) -> list[str]:
    return [element.value for element in getattr(at, kind)]


def html(at: AppTest) -> str:
    """Tout le HTML affiché par st.html (lectures d'étrier, frise, pastilles...), entités décodées."""
    return unescape("\n".join(e.proto.body for e in at.get("html")))


def by_label(elements, label: str):
    """Le widget dont l'étiquette est `label` (exactement un)."""
    found = [e for e in elements if e.label == label]
    assert len(found) == 1, f"{label!r} parmi {[e.label for e in elements]}"
    return found[0]


def test_new_patient_opens_her_file(ui, api):
    at = ui(PATIENTES)
    assert texts(at, "title") == ["Patientes"]
    assert any("Aucune patiente" in i for i in texts(at, "info"))
    assert "API connectée (sqlite)" in html(at) and "Aide à la décision" in html(at)

    by_label(at.button, "Nouvelle patiente").click().run()
    by_label(at.text_input, "Code patiente").input("P-0007")
    by_label(at.text_area, "Notes").input("G1P0")
    by_label(at.button, "Créer le dossier").click().run()
    assert not at.exception
    patient = api.list_patients()[0]
    assert texts(at, "title") == ["P-0007"] and at.query_params["id"] == str(patient["id"])
    assert texts(at, "success") == ["Dossier P-0007 créé."] and patient["notes"] == "G1P0"


def test_patient_code_is_required_and_unique(ui, api):
    api.create_patient("P-0001")
    at = ui(PATIENTES)
    by_label(at.button, "Nouvelle patiente").click().run()
    by_label(at.button, "Créer le dossier").click().run()
    assert "Le code patiente est obligatoire." in texts(at, "error")
    by_label(at.text_input, "Code patiente").input("P-0001")
    by_label(at.button, "Créer le dossier").click().run()
    assert any("P-0001 existe déjà" in e for e in texts(at, "error"))
    assert len(api.list_patients()) == 1


def test_patient_list_search_and_filters(ui, api):
    today = date.today()
    first = api.create_patient("P-0001", today - timedelta(weeks=20))
    api.create_patient("P-0002")
    api.create_patient("B-0003", today - timedelta(weeks=30))
    api.create_exam(first["id"], today, [{"kind": "hc", "value_mm": 175.0, "source": "ia"}])
    at = ui(PATIENTES)
    table = at.dataframe[0].value
    assert sorted(table["Code"]) == ["B-0003", "P-0001", "P-0002"]
    assert list(table.loc[table["Code"] == "P-0001", "À valider"]) == [1]
    by_label(at.text_input, "Rechercher").input("p-00").run()  # recherche faite par l'API (?q=)
    assert sorted(at.dataframe[0].value["Code"]) == ["P-0001", "P-0002"]
    by_label(at.segmented_control, "Filtre").set_value("Mesures à valider").run()
    assert list(at.dataframe[0].value["Code"]) == ["P-0001"]
    by_label(at.segmented_control, "Filtre").set_value("Sans DDR").run()
    assert list(at.dataframe[0].value["Code"]) == ["P-0002"]
    by_label(at.text_input, "Rechercher").input("X").run()
    assert any("Aucune patiente dont le code contient « X »" in i for i in texts(at, "info"))


def test_patient_file_shows_timeline_growth_and_readouts(ui, api):
    exam_day = date.today()
    patient = api.create_patient("P-0003", exam_day - timedelta(weeks=30))
    api.create_exam(patient["id"], exam_day, [{"kind": "hc", "value_mm": 280.0}, {"kind": "ac", "value_mm": 260.0},
                                               {"kind": "fl", "value_mm": 57.0}])
    at = ui(DOSSIER, id=str(patient["id"]))
    page = html(at)
    assert "Terme 30 SA + 0 j" in page and "3e trimestre" in page
    assert "Grossesse et échographies recommandées" in page and "Échographie du 3e trimestre" in page
    assert '<span class="fv-readout__value">280,0<small>mm</small>' in page
    assert "Croissance p10 à p90" in page and "Validée" in page
    assert len(at.get("plotly_chart")) == 1
    assert [b.label for b in at.button].count("Corriger") == 3  # mesures saisies : corrigeables, jamais à valider
    assert not [b for b in at.button if b.label in ("Valider", "Rejeter")]


def test_new_exam_is_saved_and_invalid_values_are_refused(ui, api):
    patient = api.create_patient("P-0004", date.today() - timedelta(weeks=22))
    at = ui(DOSSIER, id=str(patient["id"]))
    by_label(at.button, "Nouvel examen").click().run()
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


def ai_exam(api, patient: dict, measures: dict[str, float]) -> dict:
    return api.create_exam(patient["id"], date.today(), [{"kind": k, "value_mm": v, "source": "ia",
                                                          "model_version": "2026-10-09T18:42:00"}
                                                         for k, v in measures.items()])


def test_doctor_validates_corrects_and_rejects_ai_measurements(ui, api):
    patient = api.create_patient("P-0009", date.today() - timedelta(weeks=30))
    exam = ai_exam(api, patient, {"hc": 280.0, "ac": 260.0, "fl": 57.0})
    ids = {m["kind"]: m["id"] for m in exam["measurements"]}
    at = ui(DOSSIER, id=str(patient["id"]))
    assert "3 mesure(s) de l'IA à valider" in html(at) and "Synthèse provisoire" in html(at)
    assert "modèle du 09/10/2026" in html(at)

    at.button(key=f"valider_{ids['hc']}").click().run()
    assert "PC validé." in texts(at, "success")
    at.button(key=f"rejeter_{ids['fl']}").click().run()
    at.button(key=f"corriger_{ids['ac']}").click().run()
    by_label(at.text_input, "PA corrigé (mm)").input("251,4")
    by_label(at.text_input, "Motif (facultatif)").input("coupe trop haute")
    by_label(at.button, "Enregistrer la correction").click().run()
    assert not at.exception and "PA corrigé : 251,4 mm." in texts(at, "success")
    statuses = {m["kind"]: (m["status"], m["value_mm"], m["ai_value_mm"]) for m in api.list_exams(patient["id"])[0]
                ["measurements"]}
    assert statuses == {"hc": ("validee", 280.0, 280.0), "ac": ("corrigee", 251.4, 260.0),
                        "fl": ("rejetee", 57.0, 57.0)}
    page = html(at)
    assert "Corrigée" in page and "Rejetée" in page and "fv-readout__was" in page
    at.button(key=f"retablir_{ids['fl']}").click().run()
    assert api.list_exams(patient["id"])[0]["pending_reviews"] == 0


def test_validate_a_whole_exam_from_the_workstation(ui, api):
    today = date.today()
    patient = api.create_patient("P-0101", today - timedelta(weeks=30))
    exam = ai_exam(api, patient, {"hc": 250.0, "ac": 220.0, "fl": 50.0})  # PAG sévère
    api.create_patient("P-0102", today - timedelta(weeks=20, days=2))  # écho T2 à faire
    at = ui()
    assert texts(at, "title") == ["Poste de travail"]
    page = html(at)
    assert '<span class="fv-strip__count">3</span><span class="fv-strip__label">mesures de l\'IA à valider' in page
    assert "PAG sévère, < p3" in page and "P-0102" in page and "Échographie du 2e trimestre" in page
    at.button(key=f"valider_{exam['id']}").click().run()
    assert not at.exception and "Mesures de P-0101 validées." in texts(at, "success")
    assert api.worklist()["pending"] == []
    assert "Aucune mesure en attente" in html(at)

    at.button(key=f"ouvrir_alerte_{patient['id']}").click().run()
    assert texts(at, "title") == ["P-0101"]


def test_workstation_shortcuts(ui, api):
    api.create_patient("P-0201")
    at = ui()
    by_label(at.button, "Créer un dossier").click().run()
    assert by_label(at.text_input, "Code patiente")  # fenêtre « Nouvelle patiente » ouverte
    at = ui()
    choice = by_label(at.selectbox, "Dossier")
    choice.select_index(choice.options.index("P-0201")).run()
    at.button(key="accueil_ouvrir").click().run()
    assert texts(at, "title") == ["P-0201"]
    at = ui()
    by_label(at.button, "Ouvrir l'analyse").click().run()
    assert texts(at, "title") == ["Analyser une échographie"]


def test_patient_file_can_be_edited(ui, api):
    patient = api.create_patient("P-0301")
    at = ui(DOSSIER, id=str(patient["id"]))
    by_label(at.button, "Modifier le dossier").click().run()
    by_label(at.text_input, "Code patiente").input("P-0302")
    by_label(at.button, "Enregistrer les modifications").click().run()
    assert not at.exception and texts(at, "title") == ["P-0302"] and "Dossier modifié." in texts(at, "success")


def test_exam_and_patient_deletion_ask_for_confirmation(ui, api):
    patient = api.create_patient("P-0006")
    exam = api.create_exam(patient["id"], date.today(), [{"kind": "hc", "value_mm": 250.0}])
    at = ui(DOSSIER, id=str(patient["id"]))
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
    at = ui(DOSSIER, id=str(patient["id"]))
    by_label(at.button, "Analyser une échographie").click().run()
    assert not at.exception
    assert texts(at, "title") == ["Analyser une échographie"] and at.query_params["patiente"] == str(patient["id"])


def test_patient_file_without_id_offers_a_choice(ui, api):
    api.create_patient("P-0005")
    at = ui(DOSSIER)
    assert by_label(at.selectbox, "Patiente").options == ["P-0005"]
    by_label(at.selectbox, "Patiente").select_index(0).run()
    assert texts(at, "title") == ["P-0005"]


def test_deleted_patient_sends_back_to_the_list(ui, api):
    at = ui(DOSSIER, id="999")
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
    at = ui(ANALYSE)
    assert "En attente" in html(at) and "fan_still.svg" in html(at)
    by_label(at.segmented_control, "Source").set_value("Démonstration").run()
    assert "PC de référence 175,3 mm" in by_label(at.selectbox, "Image").value.title
    assert by_label(at.number_input, "Taille d'un pixel (mm)").value == 0.1234
    by_label(at.button, "Analyser l'image").click().run()
    assert not at.exception
    assert any("Aucun modèle ONNX" in w for w in texts(at, "warning"))
    by_label(at.button, "Recharger les modèles").click().run()  # poste local : administrateur
    assert any("Modèles chargés" in s for s in texts(at, "success"))


def register(api, email: str, role: str = "medecin") -> None:
    with SessionLocal() as db:
        db.add(User(email=email, full_name="Dr Test", hashed_password=hash_password("motdepasse123"), role=role))
        db.commit()


def test_login_is_required_when_auth_is_enabled(ui, api, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    at = ui()
    assert texts(at, "title") == ["Connexion"] and "fan.svg" in html(at)
    assert [t.label for t in at.tabs] == ["Se connecter", "Créer un compte"]
    at.text_input(key="email_Se connecter").input("dr@emsi.ma")
    at.text_input(key="password_Se connecter").input("court")
    at.button(key="FormSubmitter:form_Se connecter-Se connecter").click().run()
    assert texts(at, "error") == ["Renseignez l'e-mail et un mot de passe d'au moins 8 caractères."]

    at.text_input(key="email_Créer un compte").input("dr@emsi.ma")
    at.text_input(key="password_Créer un compte").input("motdepasse123")
    at.button(key="FormSubmitter:form_Créer un compte-Créer un compte").click().run()
    assert not at.exception and texts(at, "title") == ["Poste de travail"]
    assert at.session_state[session.TOKEN_KEY] and at.session_state[session.USER_KEY]["role"] == "medecin"
    by_label(at.button, "Se déconnecter").click().run()
    assert texts(at, "title") == ["Connexion"]


def test_wrong_password_and_disabled_account(ui, api, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    register(api, "dr@emsi.ma")
    at = ui()
    at.text_input(key="email_Se connecter").input("dr@emsi.ma")
    at.text_input(key="password_Se connecter").input("mauvais-mot-de-passe")
    at.button(key="FormSubmitter:form_Se connecter-Se connecter").click().run()
    assert texts(at, "error") == ["E-mail ou mot de passe incorrect."]
    with SessionLocal() as db:
        db.query(User).filter_by(email="dr@emsi.ma").update({"is_active": False})
        db.commit()
    at.text_input(key="password_Se connecter").input("motdepasse123")
    at.button(key="FormSubmitter:form_Se connecter-Se connecter").click().run()
    assert any("Compte désactivé" in e for e in texts(at, "error"))


def test_a_doctor_sees_neither_admin_pages_nor_deletions(ui, api, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    register(api, "dr@emsi.ma")
    at = ui()
    at.text_input(key="email_Se connecter").input("dr@emsi.ma")
    at.text_input(key="password_Se connecter").input("motdepasse123")
    at.button(key="FormSubmitter:form_Se connecter-Se connecter").click().run()
    assert texts(at, "title") == ["Poste de travail"] and "Dr Test" in html(at)
    api.token = at.session_state[session.TOKEN_KEY]
    patient = api.create_patient("P-0401")
    api.create_exam(patient["id"], date.today(), [{"kind": "hc", "value_mm": 250.0}])
    at.switch_page(DOSSIER).run()
    at.query_params["id"] = str(patient["id"])
    at.run()
    assert texts(at, "title") == ["P-0401"]
    assert not [b for b in at.button if b.label in ("Supprimer", "Supprimer la patiente")]
    with pytest.raises(ValueError, match="Could not find a navigation page"):
        at.switch_page("views/administration.py")  # absent de la navigation d'un médecin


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
    at = ui(ANALYSE, patiente=str(patient["id"]))
    by_label(at.segmented_control, "Source").set_value("Démonstration").run()
    by_label(at.segmented_control, "Mesurer").set_value("abdomen").run()
    by_label(at.button, "Analyser l'image").click().run()
    assert not at.exception
    page = html(at)
    assert '<span class="fv-readout__label">PA</span>' in page and "AG " in page and "Coupe optimale" in page
    assert "Image figée" in page and "Calcul" in page
    assert any("Temps de calcul" in c for c in texts(at, "caption"))
    by_label(at.button, "Ajouter à son suivi").click().run()
    assert not at.exception and texts(at, "title") == ["P-0200"]
    (exam,) = api.list_exams(patient["id"])
    assert [(m["kind"], m["source"], m["status"]) for m in exam["measurements"]] == [("ac", "ia", "a_valider")]

    at = ui(ANALYSE)
    by_label(at.segmented_control, "Source").set_value("Démonstration").run()
    by_label(at.segmented_control, "Mesurer").set_value("tete").run()
    by_label(at.button, "Analyser l'image").click().run()
    page = html(at)
    assert "Cerveau : visible" in page and "Ventricules latéraux : non visibles" in page
    assert any("Modèle de la tête absent" in w for w in texts(at, "warning"))


def test_dashboard_shows_usage_and_ai_quality(ui, api):
    patient = api.create_patient("P-0500", date.today() - timedelta(weeks=30))
    exam = ai_exam(api, patient, {"hc": 280.0, "bpd": 75.0})
    hc = next(m["id"] for m in exam["measurements"] if m["kind"] == "hc")
    api.review(patient["id"], exam["id"], hc, "corriger", 282.0)
    at = ui("views/tableau.py")
    assert texts(at, "title") == ["Tableau de bord"] and not at.exception
    page = html(at)
    assert "requêtes de l'API" in page and "mesures de l'IA validées sans correction" in page
    assert len(at.get("plotly_chart")) >= 2  # activité, temps de réponse, décisions...
    assert any("Écart moyen entre l'IA et la valeur corrigée : 2,0 mm (PC 2,0 mm)." in c for c in texts(at, "caption"))
    by_label(at.segmented_control, "Période").set_value("30 jours").run()
    assert not at.exception


def test_automation_page_sends_a_test_event(ui, api):
    at = ui("views/automatisations.py")
    assert texts(at, "title") == ["Automatisations"]
    assert "N8N_WEBHOOK_URL non configurée" in html(at)
    assert "Webhook" in html(at) and "HTTP Request" in html(at)
    by_label(at.button, "Envoyer un événement de test").click().run()
    assert not at.exception
    assert any("Test non envoyé" in w for w in texts(at, "warning"))
    assert list(at.dataframe[0].value["Événement"]) == ["Test"]


def test_accounts_and_audit_page(ui, api, monkeypatch):
    register(api, "dr@emsi.ma")
    api.create_patient("P-0600")
    at = ui("views/administration.py")
    assert texts(at, "title") == ["Comptes et audit"] and [t.label for t in at.tabs] == ["Comptes", "Journal d'audit"]
    assert by_label(at.button, "Enregistrer les modifications").disabled  # rien de modifié
    journal = next(d.value for d in at.dataframe if "Action" in d.value.columns)
    assert list(journal["Action"]) == ["Dossier créé"] and list(journal["Auteur"]) == ["poste-local"]
