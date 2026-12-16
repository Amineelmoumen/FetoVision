"""Observabilité (journal des requêtes, statistiques), automatisation n8n, mise à niveau du schéma."""
from __future__ import annotations

import json
import sqlite3
from datetime import date, timedelta

import httpx
import numpy as np
import pytest
from sqlalchemy import inspect, text

from app.config import settings
from app.database import ensure_schema, make_engine
from app.services import automation, registry
from test_api import export_multiclass, post_image

WEBHOOK = "http://n8n.test:5678/webhook/fetovision-secret-path"


def growth_alert_exam(client) -> tuple[int, dict]:
    """Patiente à 30 SA dont le poids estimé est sous p3 (PAG sévère : alerte de croissance)."""
    today = date.today()
    pid = client.post("/api/patients", json={"code": "P-0400", "lmp_date": (today - timedelta(weeks=30)).isoformat()}
                      ).json()["id"]
    r = client.post(f"/api/patients/{pid}/exams", json={"exam_date": today.isoformat(), "measurements": [
        {"kind": "hc", "value_mm": 250}, {"kind": "ac", "value_mm": 220}, {"kind": "fl", "value_mm": 50}]})
    assert r.status_code == 201, r.text
    assert r.json()["assessment"]["growth"]["code"] == "sga_severe"
    return pid, r.json()


def test_requests_are_timed_and_logged_by_route(client):
    created = client.post("/api/patients", json={"code": "P-0300"})
    assert float(created.headers["X-Process-Time-Ms"]) >= 0
    client.get(f"/api/patients/{created.json()['id']}")
    assert client.get("/api/patients/999").status_code == 404
    stats = client.get("/api/stats", params={"days": 7}).json()
    assert stats["totals"]["requests"] == 3 and stats["totals"]["client_errors"] == 1
    assert stats["totals"]["server_errors"] == 0 and stats["latency"]["error_rate"] == 0
    routes = {(r["method"], r["route"]): r for r in stats["routes"]}
    assert routes[("GET", "/api/patients/{patient_id}")]["count"] == 2  # gabarit de route, pas l'adresse
    assert len(stats["requests_per_day"]) == 7 and stats["requests_per_day"][-1]["count"] == 3
    assert stats["latency"]["p95_ms"] >= stats["latency"]["p50_ms"] > 0
    assert client.get("/api/stats").json()["totals"]["requests"] == 3  # le tableau de bord ne se compte pas
    assert client.get("/api/stats", params={"days": 0}).status_code == 422


def test_review_quality_is_measured(client):
    today = date.today()
    pid = client.post("/api/patients", json={"code": "P-0301", "lmp_date": (today - timedelta(weeks=25)).isoformat()}
                      ).json()["id"]
    exam = client.post(f"/api/patients/{pid}/exams", json={"exam_date": today.isoformat(), "measurements": [
        {"kind": "hc", "value_mm": 230, "source": "ia"}, {"kind": "bpd", "value_mm": 62, "source": "ia"},
        {"kind": "ac", "value_mm": 210, "source": "ia"}]}).json()
    url = f"/api/patients/{pid}/exams/{exam['id']}/measurements"
    ids = {m["kind"]: m["id"] for m in exam["measurements"]}
    client.patch(f"{url}/{ids['hc']}", json={"action": "valider"})
    client.patch(f"{url}/{ids['bpd']}", json={"action": "corriger", "value_mm": 64})
    review = client.get("/api/stats").json()["review"]
    assert review | {"correction_mae_by_kind": None} == {
        "proposed": 3, "pending": 1, "validated": 1, "corrected": 1, "rejected": 0, "acceptance_rate": 0.5,
        "correction_mae_mm": 2.0, "correction_mae_by_kind": None}
    assert review["correction_mae_by_kind"] == {"bpd": 2.0}


def test_analysis_is_timed_and_logged(client, tmp_path, monkeypatch):
    pytest.importorskip("torch")
    onnx_dir = tmp_path / "onnx"
    export_multiclass(onnx_dir, "abdomen_unet", "acouslic", ["fond", "abdomen_optimal", "abdomen_sous_optimal"], 1)
    monkeypatch.setattr(settings, "models_dir", onnx_dir)
    registry.reload_models()
    body = post_image(client, np.full((120, 160), 90, np.uint8), pixel_size_mm="0.28", target="abdomen").json()
    timings = body["timings_ms"]
    assert {"decode", "segmentation", "render", "total"} <= set(timings)
    assert timings["total"] >= timings["segmentation"]
    stats = client.get("/api/stats").json()
    assert stats["totals"]["analyses"] == 1 and stats["analyses_per_day"][-1]["count"] == 1
    assert stats["targets"] == [{"label": "abdomen", "count": 1}]
    assert stats["planes"] == [{"label": "Sans classifieur", "count": 1}]
    assert stats["stages_ms"]["segmentation"] > 0 and stats["analysis_ms"]["p50_ms"] > 0
    assert {(s["key"], s["metric"]) for s in stats["models"]} == {("abdomen", "val_dice")}


def test_events_are_only_logged_without_webhook(client):
    growth_alert_exam(client)
    status = client.get("/api/automation/status").json()
    assert status["enabled"] is False and status["target"] is None and status["counts"] == {"desactive": 2}
    events = client.get("/api/automation/events").json()
    assert [e["event"] for e in events] == ["alerte.croissance", "examen.cree"]
    assert "N8N_WEBHOOK_URL" in events[0]["detail"]
    assert client.get("/api/stats").json()["totals"]["growth_alerts"] == 1
    assert client.get("/api/worklist").json()["alerts"][0]["growth"]["code"] == "sga_severe"


@pytest.fixture()
def n8n(monkeypatch):
    """Faux n8n : enregistre les requêtes reçues ; `reply` choisit la réponse."""
    received: list[httpx.Request] = []
    state = {"reply": lambda request: httpx.Response(200, json={"ok": True})}

    def handler(request: httpx.Request) -> httpx.Response:
        received.append(request)
        return state["reply"](request)

    monkeypatch.setattr(settings, "n8n_webhook_url", WEBHOOK)
    monkeypatch.setattr(settings, "n8n_secret", "s3cret")
    monkeypatch.setattr(automation, "transport", httpx.MockTransport(handler))
    return received, state


def test_growth_alert_is_sent_to_n8n(client, n8n):
    received, _ = n8n
    pid, exam = growth_alert_exam(client)
    assert [r.headers["X-FetoVision-Event"] for r in received] == ["examen.cree", "alerte.croissance"]
    assert all(r.headers["X-FetoVision-Secret"] == "s3cret" for r in received)
    alert = json.loads(received[1].content)
    assert alert["event"] == "alerte.croissance" and alert["patient"] == {"id": pid, "code": "P-0400"}
    assert alert["exam"]["efw_percentile"] < 3 and alert["exam"]["growth"]["alert"] is True
    assert alert["link"].endswith(f"/dossier?id={pid}") and "disclaimer" in alert
    assert set(alert["exam"]["measurements_mm"]) == {"hc", "ac", "fl"}
    events = client.get("/api/automation/events").json()
    assert {(e["status"], e["http_status"]) for e in events} == {("envoye", 200)}
    status = client.get("/api/automation/status").json()
    assert status["enabled"] and status["secret"] and status["target"] == "n8n.test:5678"  # jamais le chemin


def test_weekly_report_reads_stats_with_the_shared_secret(client, n8n, monkeypatch):
    monkeypatch.setattr(settings, "auth_enabled", True)
    assert client.get("/api/stats").status_code == 401
    assert client.get("/api/stats", headers={"X-FetoVision-Secret": "faux"}).status_code == 401
    ok = client.get("/api/stats", params={"days": 7}, headers={"X-FetoVision-Secret": "s3cret"})
    assert ok.status_code == 200 and ok.json()["days"] == 7
    assert client.get("/api/patients", headers={"X-FetoVision-Secret": "s3cret"}).status_code == 401
    monkeypatch.setattr(settings, "n8n_secret", "")
    assert client.get("/api/stats", headers={"X-FetoVision-Secret": ""}).status_code == 401


def test_n8n_failures_are_recorded(client, n8n):
    _, state = n8n
    state["reply"] = lambda request: httpx.Response(500, text="workflow inactif")
    sent = client.post("/api/automation/test").json()
    assert sent["status"] == "echec" and sent["http_status"] == 500 and "workflow inactif" in sent["detail"]

    def down(request):
        raise httpx.ConnectError("refusée", request=request)

    state["reply"] = down
    sent = client.post("/api/automation/test").json()
    assert sent["status"] == "echec" and sent["http_status"] is None and "injoignable" in sent["detail"]
    state["reply"] = lambda request: httpx.Response(200, json={"ok": True})
    assert client.post("/api/automation/test").json()["status"] == "envoye"
    audit = client.get("/api/admin/audit", params={"action": "automatisation."}).json()
    assert len(audit) == 3


def test_a_review_that_creates_an_alert_notifies_n8n(client, n8n):
    received, _ = n8n
    today = date.today()
    pid = client.post("/api/patients", json={"code": "P-0401", "lmp_date": (today - timedelta(weeks=30)).isoformat()}
                      ).json()["id"]
    exam = client.post(f"/api/patients/{pid}/exams", json={"exam_date": today.isoformat(), "measurements": [
        {"kind": "hc", "value_mm": 280, "source": "ia"}, {"kind": "ac", "value_mm": 260, "source": "ia"},
        {"kind": "fl", "value_mm": 57, "source": "ia"}]}).json()
    assert exam["assessment"]["growth"]["alert"] is False and len(received) == 1  # examen.cree seulement
    ac = next(m["id"] for m in exam["measurements"] if m["kind"] == "ac")
    client.patch(f"/api/patients/{pid}/exams/{exam['id']}/measurements/{ac}", json={"action": "corriger",
                                                                                    "value_mm": 215})
    assert [r.headers["X-FetoVision-Event"] for r in received] == ["examen.cree", "alerte.croissance"]


OLD_SCHEMA = """
CREATE TABLE users (id INTEGER PRIMARY KEY, email VARCHAR(255) UNIQUE, full_name VARCHAR(255),
    hashed_password VARCHAR(255), role VARCHAR(32), created_at DATETIME);
CREATE TABLE patients (id INTEGER PRIMARY KEY, code VARCHAR(64) UNIQUE, lmp_date DATE, birth_year INTEGER,
    notes TEXT, created_at DATETIME);
CREATE TABLE exams (id INTEGER PRIMARY KEY, patient_id INTEGER REFERENCES patients(id), exam_date DATE,
    notes TEXT, created_at DATETIME);
CREATE TABLE measurements (id INTEGER PRIMARY KEY, exam_id INTEGER REFERENCES exams(id), kind VARCHAR(8),
    value_mm FLOAT, source VARCHAR(16), model_version VARCHAR(64), created_at DATETIME);
INSERT INTO users VALUES (1, 'dr@emsi.ma', '', 'x', 'medecin', '2026-10-01 10:00:00');
INSERT INTO patients VALUES (1, 'P-0001', '2026-05-01', NULL, '', '2026-10-01 10:00:00');
INSERT INTO exams VALUES (1, 1, '2026-10-01', '', '2026-10-01 10:00:00');
INSERT INTO measurements VALUES (1, 1, 'hc', 250.0, 'ia', 'v1', '2026-10-01 10:00:00');
INSERT INTO measurements VALUES (2, 1, 'fl', 50.0, 'manuel', NULL, '2026-10-01 10:00:00');
"""


def test_an_old_database_is_upgraded_in_place(tmp_path):
    path = tmp_path / "ancienne.db"
    with sqlite3.connect(path) as conn:
        conn.executescript(OLD_SCHEMA)
    engine = make_engine(f"sqlite:///{path.as_posix()}")
    added = ensure_schema(engine)
    assert {"users.is_active", "users.last_login_at", "patients.updated_at", "exams.updated_at", "measurements.status",
            "measurements.ai_value_mm", "measurements.reviewed_by", "measurements.reviewed_at"} == set(added)
    tables = set(inspect(engine).get_table_names())
    assert {"audit_events", "request_logs", "analysis_logs", "automation_events"} <= tables
    with engine.connect() as conn:
        assert dict(conn.execute(text("SELECT source, status FROM measurements")).all()) == {"ia": "a_valider",
                                                                                            "manuel": "validee"}
        assert conn.execute(text("SELECT is_active FROM users")).scalar() == 1
    assert ensure_schema(engine) == []  # idempotent
    engine.dispose()
