"""Contrat entre l'interface Streamlit et l'API : chaque méthode du client contre la vraie API."""
from __future__ import annotations

from datetime import date, timedelta

import cv2
import httpx
import numpy as np
import pytest

from app.config import settings
from fetovision_ui.api import UNREACHABLE, ApiClient, ApiError


def png_bytes() -> bytes:
    ok, buffer = cv2.imencode(".png", np.zeros((64, 64), np.uint8))
    assert ok
    return buffer.tobytes()


def test_health_has_the_fields_shown_in_the_banner(api):
    health = api.health()
    assert {"auth_enabled", "database_backend", "models", "disclaimer"} <= set(health)
    assert health["models"] == []


def test_patient_exam_growth_and_report(api):
    exam_day = date(2026, 6, 1)
    patient = api.create_patient("  P-0001 ", exam_day - timedelta(weeks=38))
    assert patient["code"] == "P-0001" and patient["exam_count"] == 0
    assert {"id", "lmp_date", "ga_today_label"} <= set(patient)

    measures = [{"kind": "hc", "value_mm": 330.0}, {"kind": "ac", "value_mm": 340.0}, {"kind": "fl", "value_mm": 73.0},
                {"kind": "bpd", "value_mm": 92.0, "source": "ia", "model_version": "2026-10-01"}]
    exam = api.create_exam(patient["id"], exam_day, measures, "contrôle")
    assessment = exam["assessment"]
    assert assessment["ga_reference_label"] == "38 SA + 0 j"
    assert {"efw_g", "efw_percentile", "efw_formula", "ga_biometry_weeks"} <= set(assessment)
    assert {"code", "label", "alert"} <= set(assessment["growth"])
    assert {m["source"] for m in exam["measurements"]} == {"manuel", "ia"}

    assert [e["id"] for e in api.list_exams(patient["id"])] == [exam["id"]]
    growth = api.growth(patient["id"])
    assert growth["points"][0]["efw_g"] == pytest.approx(assessment["efw_g"])
    assert set(growth["reference"][0]) == {"ga_weeks", "p3", "p10", "p50", "p90", "p97"}
    assert api.report_pdf(patient["id"], exam["id"])[:4] == b"%PDF"
    assert api.get_patient(patient["id"])["exam_count"] == 1

    api.delete_exam(patient["id"], exam["id"])
    api.delete_patient(patient["id"])
    with pytest.raises(ApiError) as missing:
        api.get_patient(patient["id"])
    assert missing.value.status == 404 and missing.value.message == "Patiente introuvable"


def test_errors_are_readable(api):
    api.create_patient("P-0002")
    with pytest.raises(ApiError) as duplicate:
        api.create_patient("P-0002")
    assert duplicate.value.status == 409 and "P-0002" in duplicate.value.message
    patient = api.list_patients()[0]
    with pytest.raises(ApiError) as invalid:
        api.create_exam(patient["id"], date(2026, 6, 1), [{"kind": "hc", "value_mm": -3}])
    assert invalid.value.status == 422
    assert "value_mm" in invalid.value.message and "{" not in invalid.value.message


def test_analyze_without_models_and_bad_files(api):
    with pytest.raises(ApiError) as no_model:
        api.analyze("tete.png", png_bytes(), pixel_size_mm=0.12)
    assert no_model.value.status == 503 and "ONNX" in no_model.value.message
    with pytest.raises(ApiError) as not_image:
        api.analyze("notes.txt", b"pas une image")
    assert not_image.value.status == 400
    assert api.reload_models() == {} and api.models() == {}


def test_login_flow(api, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    with pytest.raises(ApiError) as anonymous:
        api.list_patients()
    assert anonymous.value.status == 401
    api.register("dr@emsi.ma", "motdepasse123", "Dr Test")
    with pytest.raises(ApiError) as wrong:
        api.login("dr@emsi.ma", "mauvais-mot-de-passe")
    assert wrong.value.status == 401
    token = api.login("dr@emsi.ma", "motdepasse123")
    assert token and api.token == token
    assert api.me()["email"] == "dr@emsi.ma"
    assert api.list_patients() == []


def test_unreachable_api_gives_a_clear_message():
    api = ApiClient(httpx.Client(base_url="http://127.0.0.1:9", timeout=2))
    with pytest.raises(ApiError) as unreachable:
        api.health()
    assert unreachable.value.status == 0 and unreachable.value.message == UNREACHABLE


def test_review_workflow_through_the_client(api):
    today = date.today()
    patient = api.create_patient("P-0003", today - timedelta(weeks=30), notes="G2P1")
    assert patient["notes"] == "G2P1" and patient["trimester"] == 3
    updated = api.update_patient(patient["id"], "P-0033", today - timedelta(weeks=30), notes="G2P1, HTA")
    assert updated["code"] == "P-0033" and updated["notes"] == "G2P1, HTA"
    exam = api.create_exam(patient["id"], today, [{"kind": "hc", "value_mm": 280.0, "source": "ia"},
                                                  {"kind": "ac", "value_mm": 260.0, "source": "ia"}])
    assert exam["provisional"] and [p["patient_code"] for p in api.worklist()["pending"]] == ["P-0033", "P-0033"]
    ids = {m["kind"]: m["id"] for m in exam["measurements"]}
    corrected = api.review(patient["id"], exam["id"], ids["hc"], "corriger", 284.0, note="étriers")
    assert next(m for m in corrected["measurements"] if m["kind"] == "hc")["ai_value_mm"] == 280.0
    with pytest.raises(ApiError) as missing_value:
        api.review(patient["id"], exam["id"], ids["ac"], "corriger")
    assert missing_value.value.status == 422
    validated = api.validate_exam(patient["id"], exam["id"])
    assert validated["pending_reviews"] == 0 and not validated["provisional"]
    with_fl = api.add_measurement(patient["id"], exam["id"], "fl", 57.0)
    assert with_fl["assessment"]["efw_g"] is not None
    fl = next(m["id"] for m in with_fl["measurements"] if m["kind"] == "fl")
    assert "fl" not in {m["kind"] for m in api.delete_measurement(patient["id"], exam["id"], fl)["measurements"]}
    moved = api.update_exam(patient["id"], exam["id"], today - timedelta(days=1), "revu")
    assert moved["notes"] == "revu"
    timeline = api.timeline(patient["id"])
    assert [w["key"] for w in timeline["windows"]] == ["T1", "T2", "T3"]
    assert api.list_patients(q="0033")[0]["id"] == patient["id"] and api.list_patients(q="zzz") == []


def test_dashboard_automation_and_admin_calls(api):
    api.create_patient("P-0004")
    stats = api.stats(30)
    assert stats["days"] == 30 and len(stats["requests_per_day"]) == 30 and stats["totals"]["patients"] == 1
    status = api.automation_status()
    assert status["enabled"] is False
    sent = api.automation_test()
    assert sent["event"] == "test" and sent["status"] == "desactive"
    assert [e["event"] for e in api.automation_events()] == ["test"]
    assert api.users() == []  # poste local : pas de comptes
    actions = [e["action"] for e in api.audit()]
    assert actions == ["automatisation.test", "patiente.creation"]
    assert [e["action"] for e in api.audit(action="patiente.")] == ["patiente.creation"]


def test_roles_through_the_client(api, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    api.register("dr@emsi.ma", "motdepasse123", "Dr Test")
    api.login("dr@emsi.ma", "motdepasse123")
    assert api.me()["role"] == "medecin"
    with pytest.raises(ApiError) as forbidden:
        api.users()
    assert forbidden.value.status == 403 and forbidden.value.message == "Action réservée aux administrateurs"
    patient = api.create_patient("P-0005")
    with pytest.raises(ApiError) as cannot_delete:
        api.delete_patient(patient["id"])
    assert cannot_delete.value.status == 403
