"""Rôles et JWT (séance 6), CRUD complet (séances 3-4), validation des mesures de l'IA, audit, frise."""
from __future__ import annotations

import importlib.util
from datetime import date, timedelta
from pathlib import Path

import jwt
import pytest

from app.config import settings
from app.database import SessionLocal
from app.models import User
from app.security import hash_password

ROOT = Path(__file__).resolve().parents[2]
PASSWORD = "motdepasse123"


def make_user(email: str, role: str = "medecin", active: bool = True) -> int:
    with SessionLocal() as db:
        user = User(email=email, full_name="", hashed_password=hash_password(PASSWORD), role=role, is_active=active)
        db.add(user)
        db.commit()
        return user.id


def login(client, email: str) -> dict:
    r = client.post("/api/auth/token", data={"username": email, "password": PASSWORD})
    assert r.status_code == 200, r.text
    return {"Authorization": f"Bearer {r.json()['access_token']}"}


@pytest.fixture()
def secured(client, monkeypatch):
    """API avec authentification : un médecin et un administrateur connectés."""
    monkeypatch.setattr(settings, "auth_enabled", True)
    r = client.post("/api/auth/register", json={"email": "Dr@EMSI.ma", "password": PASSWORD, "role": "admin"})
    assert r.status_code == 201 and r.json()["role"] == "medecin"  # le rôle ne se choisit pas à l'inscription
    make_user("admin@emsi.ma", role="admin")
    return client, login(client, "dr@emsi.ma"), login(client, "admin@emsi.ma")


def test_jwt_carries_identity_role_and_dates(secured):
    client, doctor, _ = secured
    token = doctor["Authorization"].split()[1]
    claims = jwt.decode(token, settings.jwt_secret, algorithms=["HS256"])
    assert claims["role"] == "medecin" and claims["email"] == "dr@emsi.ma" and claims["sub"].isdigit()
    assert claims["exp"] - claims["iat"] == settings.jwt_expire_minutes * 60
    me = client.get("/api/auth/me", headers=doctor).json()
    assert me["role"] == "medecin" and me["is_active"] and me["last_login_at"]
    forged = jwt.encode({**claims, "role": "admin"}, "un-autre-secret-de-32-octets-au-moins!", algorithm="HS256")
    assert client.get("/api/auth/me", headers={"Authorization": f"Bearer {forged}"}).status_code == 401


def test_401_without_token_403_without_the_role(secured):
    client, doctor, admin = secured
    assert client.get("/api/admin/users").status_code == 401
    refused = client.get("/api/admin/users", headers=doctor)
    assert refused.status_code == 403 and refused.json()["detail"] == "Action réservée aux administrateurs"
    assert [u["email"] for u in client.get("/api/admin/users", headers=admin).json()] == ["dr@emsi.ma",
                                                                                          "admin@emsi.ma"]
    pid = client.post("/api/patients", json={"code": "P-0001"}, headers=doctor).json()["id"]
    assert client.delete(f"/api/patients/{pid}", headers=doctor).status_code == 403
    assert client.post("/api/models/reload", headers=doctor).status_code == 403
    assert client.post("/api/automation/test", headers=doctor).status_code == 403
    assert client.get("/api/automation/events", headers=doctor).status_code == 403
    assert client.post("/api/models/reload", headers=admin).status_code == 200
    assert client.delete(f"/api/patients/{pid}", headers=admin).status_code == 204


def test_accounts_are_managed_by_admins_with_guards(secured, monkeypatch):
    client, doctor, admin = secured
    users = {u["email"]: u["id"] for u in client.get("/api/admin/users", headers=admin).json()}
    self_demote = client.patch(f"/api/admin/users/{users['admin@emsi.ma']}", json={"role": "medecin"}, headers=admin)
    assert self_demote.status_code == 409
    r = client.patch(f"/api/admin/users/{users['dr@emsi.ma']}", json={"is_active": False}, headers=admin)
    assert r.status_code == 200 and r.json()["is_active"] is False
    assert client.get("/api/patients", headers=doctor).status_code == 401  # jeton d'un compte désactivé
    refused = client.post("/api/auth/token", data={"username": "dr@emsi.ma", "password": PASSWORD})
    assert refused.status_code == 403 and "désactivé" in refused.json()["detail"]
    wrong = client.post("/api/auth/token", data={"username": "dr@emsi.ma", "password": "faux-mot-de-passe"})
    assert wrong.status_code == 401
    assert client.patch(f"/api/admin/users/{users['dr@emsi.ma']}", json={"role": "chef"},
                        headers=admin).status_code == 422
    assert client.patch("/api/admin/users/999", json={"role": "admin"}, headers=admin).status_code == 404
    actions = [e["action"] for e in client.get("/api/admin/audit", headers=admin).json()]
    assert {"compte.inscription", "compte.connexion", "compte.connexion_refusee", "compte.modification"} <= set(actions)

    # poste local (authentification désactivée) : le dernier administrateur actif est protégé
    monkeypatch.setattr(settings, "auth_enabled", False)
    last = client.patch(f"/api/admin/users/{users['admin@emsi.ma']}", json={"is_active": False})
    assert last.status_code == 409 and "au moins un administrateur" in last.json()["detail"]


def test_local_station_is_an_admin_without_login(client):
    me = client.get("/api/auth/me").json()
    assert me["role"] == "admin" and me["email"] == "poste-local"
    assert client.get("/api/health").json()["allow_registration"] is True


def test_patient_update_search_and_pagination(client):
    ids = [client.post("/api/patients", json={"code": f"P-000{i}"}).json()["id"] for i in (1, 2, 3)]
    page = client.get("/api/patients", params={"limit": 2})
    assert page.headers["X-Total-Count"] == "3" and [p["code"] for p in page.json()] == ["P-0003", "P-0002"]
    assert [p["code"] for p in client.get("/api/patients", params={"limit": 2, "offset": 2}).json()] == ["P-0001"]
    assert [p["code"] for p in client.get("/api/patients", params={"q": "0002"}).json()] == ["P-0002"]
    assert client.get("/api/patients", params={"limit": 0}).status_code == 422
    assert client.get("/api/patients", params={"limit": 501}).status_code == 422

    lmp = (date.today() - timedelta(weeks=20)).isoformat()
    r = client.put(f"/api/patients/{ids[0]}", json={"code": "P-0101", "lmp_date": lmp, "notes": "G2P1"})
    assert r.status_code == 200, r.text
    body = r.json()
    assert body["code"] == "P-0101" and body["ga_today_label"] == "20 SA + 0 j" and body["trimester"] == 2
    assert body["updated_at"] is not None
    assert client.put(f"/api/patients/{ids[0]}", json={"code": "P-0002"}).status_code == 409
    assert client.put("/api/patients/999", json={"code": "P-9999"}).status_code == 404
    assert client.put(f"/api/patients/{ids[0]}", json={"lmp_date": lmp}).status_code == 422  # PUT : code requis
    assert client.put(f"/api/patients/{ids[0]}", json={"code": "P-0101"}).json()["lmp_date"] is None  # remplacement


def exam_with_ai(client, pid: int, day: date, measures: dict[str, float]) -> dict:
    body = {"exam_date": day.isoformat(), "measurements": [
        {"kind": k, "value_mm": v, "source": "ia", "model_version": "2026-10-01"} for k, v in measures.items()]}
    r = client.post(f"/api/patients/{pid}/exams", json=body)
    assert r.status_code == 201, r.text
    return r.json()


def test_ai_measurements_are_reviewed_by_the_doctor(client):
    today = date.today()
    pid = client.post("/api/patients", json={"code": "P-0010", "lmp_date": (today - timedelta(weeks=30)).isoformat()}
                      ).json()["id"]
    exam = exam_with_ai(client, pid, today, {"hc": 280.0, "ac": 260.0, "fl": 57.0})
    assert {m["status"] for m in exam["measurements"]} == {"a_valider"}
    assert exam["provisional"] and exam["pending_reviews"] == 3 and exam["assessment"]["efw_g"] is not None
    assert client.get(f"/api/patients/{pid}").json()["pending_reviews"] == 3
    worklist = client.get("/api/worklist").json()
    assert [p["measurement"]["kind"] for p in worklist["pending"]] == ["hc", "ac", "fl"]

    ids = {m["kind"]: m["id"] for m in exam["measurements"]}
    url = f"/api/patients/{pid}/exams/{exam['id']}/measurements"
    r = client.patch(f"{url}/{ids['ac']}", json={"action": "valider"})
    assert r.status_code == 200
    ac = next(m for m in r.json()["measurements"] if m["kind"] == "ac")
    assert ac["status"] == "validee" and ac["reviewed_by"] == "poste-local" and ac["reviewed_at"]
    assert client.patch(f"{url}/{ids['hc']}", json={"action": "corriger"}).status_code == 422
    hc = next(m for m in client.patch(f"{url}/{ids['hc']}", json={"action": "corriger", "value_mm": 284.46}).json()
              ["measurements"] if m["kind"] == "hc")
    assert hc["status"] == "corrigee" and hc["value_mm"] == 284.5 and hc["ai_value_mm"] == 280.0
    r = client.patch(f"{url}/{ids['fl']}", json={"action": "rejeter", "note": "fémur mal coupé"}).json()
    assert r["assessment"]["efw_g"] is None and not r["provisional"]  # sans LF, plus d'EPF
    assert client.get(f"/api/patients/{pid}/growth").json()["points"][0]["fl_mm"] is None
    assert client.patch(f"{url}/999", json={"action": "valider"}).status_code == 404

    assert client.post(url, json={"kind": "hc", "value_mm": 281}).status_code == 409  # déjà présente
    added = client.post(url, json={"kind": "fl", "value_mm": 58.0})
    assert added.status_code == 201
    assert client.patch(f"{url}/{ids['fl']}", json={"action": "valider"}).status_code == 409  # LF déjà reprise
    fl = next(m for m in added.json()["measurements"] if m["kind"] == "fl" and m["status"] == "validee")
    assert fl["source"] == "manuel" and added.json()["assessment"]["efw_g"] is not None

    r = client.put(f"/api/patients/{pid}/exams/{exam['id']}", json={"exam_date": today.isoformat(), "notes": "revu"})
    assert r.status_code == 200 and r.json()["notes"] == "revu"
    second = exam_with_ai(client, pid, today - timedelta(weeks=1), {"hc": 270.0, "ac": 250.0})
    validated = client.post(f"/api/patients/{pid}/exams/{second['id']}/validate").json()
    assert {m["status"] for m in validated["measurements"]} == {"validee"}
    assert client.get("/api/worklist").json()["pending"] == []
    r = client.delete(f"{url}/{ids['fl']}")
    assert r.status_code == 200 and ids["fl"] not in [m["id"] for m in r.json()["measurements"]]

    audit = client.get("/api/admin/audit", params={"action": "mesure."}).json()
    assert {e["action"] for e in audit} == {"mesure.validation", "mesure.correction", "mesure.rejet", "mesure.ajout",
                                            "mesure.suppression"}
    correction = next(e for e in audit if e["action"] == "mesure.correction")
    assert correction["detail"] == "P-0010 · hc 280,0 mm -> 284,5 mm"
    assert correction["action_label"] == "Mesure corrigée"
    assert any("fémur mal coupé" in e["detail"] for e in audit)
    assert client.post(f"/api/patients/{pid}/exams", json={"exam_date": today.isoformat(), "measurements": [
        {"kind": "hc", "value_mm": 200}, {"kind": "hc", "value_mm": 201}]}).status_code == 422


def test_timeline_and_scheduled_ultrasounds(client):
    today = date.today()
    lmp = today - timedelta(weeks=21)
    pid = client.post("/api/patients", json={"code": "P-0020", "lmp_date": lmp.isoformat()}).json()["id"]
    client.post(f"/api/patients/{pid}/exams", json={"exam_date": (lmp + timedelta(weeks=12)).isoformat(),
                                                      "measurements": [{"kind": "hc", "value_mm": 70}]})
    timeline = client.get(f"/api/patients/{pid}/timeline").json()
    assert [w["status"] for w in timeline["windows"]] == ["faite", "en_cours", "a_venir"]
    assert timeline["exams"][0]["ga_weeks"] == pytest.approx(12) and timeline["ga_today_weeks"] == pytest.approx(21)
    assert [t["key"] for t in timeline["trimesters"]] == ["T1", "T2", "T3"]
    patient = client.get(f"/api/patients/{pid}").json()
    assert patient["next_window"]["key"] == "T2" and patient["trimester"] == 2
    due = client.get("/api/worklist").json()["due"]
    assert [(d["patient_code"], d["window"]["key"]) for d in due] == [("P-0020", "T2")]

    unknown = client.post("/api/patients", json={"code": "P-0021"}).json()
    assert {w["status"] for w in client.get(f"/api/patients/{unknown['id']}/timeline").json()["windows"]} == {
        "inconnue"}
    assert unknown["next_window"] is None and unknown["trimester"] is None


def test_report_shows_the_doctor_decisions(client):
    today = date.today()
    pid = client.post("/api/patients", json={"code": "P-0030", "lmp_date": (today - timedelta(weeks=30)).isoformat()}
                      ).json()["id"]
    exam = exam_with_ai(client, pid, today, {"hc": 280.0, "ac": 260.0, "fl": 57.0})
    hc = next(m["id"] for m in exam["measurements"] if m["kind"] == "hc")
    client.patch(f"/api/patients/{pid}/exams/{exam['id']}/measurements/{hc}", json={"action": "corriger",
                                                                                    "value_mm": 285})
    pdf = client.get(f"/api/patients/{pid}/exams/{exam['id']}/report.pdf")
    assert pdf.status_code == 200 and pdf.content[:4] == b"%PDF"


def load_create_admin():
    spec = importlib.util.spec_from_file_location("create_admin", ROOT / "scripts" / "create_admin.py")
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_create_admin_script(client, capsys):
    script = load_create_admin()
    answers = iter(["motdepasse-admin", "motdepasse-admin"])
    assert script.main(["--email", "Chef@Cabinet.ma", "--name", "Dr Chef"], prompt=lambda _: next(answers)) == 0
    with SessionLocal() as db:
        user = db.query(User).filter_by(email="chef@cabinet.ma").one()
        assert user.role == "admin" and user.full_name == "Dr Chef" and user.hashed_password.startswith("$argon2")
    assert script.main(["--email", "chef@cabinet.ma"], prompt=lambda _: "x") == 1
    make_user("dr@cabinet.ma")
    assert script.main(["--email", "dr@cabinet.ma", "--promote"]) == 0
    assert "dr@cabinet.ma est maintenant administrateur" in capsys.readouterr().out
    with pytest.raises(SystemExit):
        script.main(["--email", "autre@cabinet.ma"], prompt=lambda _: "court")
    with pytest.raises(SystemExit):
        script.main(["--email", "pas-un-email"])
