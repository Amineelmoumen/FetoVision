"""Parcours de démonstration sur la pile Docker Compose démarrée (CI, ou en local).

    docker compose up -d --build --wait
    python scripts/smoke_test_stack.py

Crée une patiente, la modifie, enregistre un examen proposé par l'IA puis le valide, lit la
courbe de croissance, la frise, la file de travail, le tableau de bord et le compte rendu PDF,
tente une analyse d'image, puis supprime la patiente. Vérifie aussi que l'interface Streamlit
répond et que ses polices sont servies.
Bibliothèque standard uniquement : utilisable sans environnement Python du projet.
"""
from __future__ import annotations

import json
import os
import struct
import sys
import time
import urllib.error
import urllib.request
import uuid
import zlib
from datetime import date, timedelta

API = os.environ.get("FETOVISION_API_URL", "http://127.0.0.1:8000").rstrip("/")
UI = os.environ.get("FETOVISION_UI_URL", "http://127.0.0.1:8501").rstrip("/")


def request(method: str, url: str, body: bytes | None = None, headers: dict | None = None) -> tuple[int, bytes]:
    req = urllib.request.Request(url, data=body, method=method, headers=headers or {})
    try:
        with urllib.request.urlopen(req, timeout=30) as res:  # nosec B310 # adresses locales de la démo
            return res.status, res.read()
    except urllib.error.HTTPError as err:
        return err.code, err.read()


def api(method: str, path: str, payload: dict | None = None, expected: int = 200):
    body = json.dumps(payload).encode() if payload is not None else None
    status, data = request(method, API + path, body, {"Content-Type": "application/json"} if body else None)
    if status != expected:
        raise AssertionError(f"{method} {path} : HTTP {status} au lieu de {expected} : {data[:300]!r}")
    return data


def tiny_png() -> bytes:
    rows = b"".join(b"\x00" + bytes(range(16)) for _ in range(16))

    def chunk(kind: bytes, data: bytes) -> bytes:
        return struct.pack(">I", len(data)) + kind + data + struct.pack(">I", zlib.crc32(kind + data))

    return (b"\x89PNG\r\n\x1a\n" + chunk(b"IHDR", struct.pack(">IIBBBBB", 16, 16, 8, 0, 0, 0, 0))
            + chunk(b"IDAT", zlib.compress(rows)) + chunk(b"IEND", b""))


def multipart(fields: dict[str, str], filename: str, content: bytes) -> tuple[bytes, str]:
    boundary = uuid.uuid4().hex
    parts = [f'--{boundary}\r\nContent-Disposition: form-data; name="{k}"\r\n\r\n{v}\r\n'.encode()
             for k, v in fields.items()]
    parts.append(f'--{boundary}\r\nContent-Disposition: form-data; name="file"; filename="{filename}"\r\n'
                 "Content-Type: image/png\r\n\r\n".encode() + content + b"\r\n")
    return b"".join(parts) + f"--{boundary}--\r\n".encode(), f"multipart/form-data; boundary={boundary}"


def step(label: str) -> None:
    print(f"  ✓ {label}")


def main() -> int:
    health = json.loads(api("GET", "/api/health"))
    assert health["status"] == "ok" and health["database"] == "ok", health
    step(f"API en ligne, base {health['database_backend']}, modèles : {health['models'] or 'aucun'}")

    exam_day = date.today()
    code = f"CI-{uuid.uuid4().hex[:8]}"
    patient = json.loads(api("POST", "/api/patients", {"code": code, "lmp_date": (exam_day - timedelta(weeks=32))
                                                       .isoformat()}, 201))
    pid = patient["id"]
    step(f"patiente {code} créée")
    renamed = json.loads(api("PUT", f"/api/patients/{pid}", {"code": code + "-B", "lmp_date": patient["lmp_date"]}))
    assert renamed["code"] == code + "-B" and renamed["trimester"] == 3, renamed
    step("dossier modifié (PUT)")
    exam = json.loads(api("POST", f"/api/patients/{pid}/exams", {"exam_date": exam_day.isoformat(), "measurements": [
        {"kind": "hc", "value_mm": 295, "source": "ia"}, {"kind": "ac", "value_mm": 280, "source": "ia"},
        {"kind": "fl", "value_mm": 62}]}, 201))
    assert exam["assessment"]["ga_reference_label"] == "32 SA + 0 j", exam["assessment"]
    assert exam["assessment"]["efw_g"] and exam["pending_reviews"] == 2, exam
    step(f"examen enregistré : EPF {exam['assessment']['efw_g']:.0f} g, {exam['assessment']['growth']['label']}")
    pending = json.loads(api("GET", "/api/worklist"))["pending"]
    assert {p["exam_id"] for p in pending} >= {exam["id"]}, pending
    validated = json.loads(api("POST", f"/api/patients/{pid}/exams/{exam['id']}/validate"))
    assert validated["pending_reviews"] == 0, validated
    step("mesures de l'IA validées par le médecin")
    timeline = json.loads(api("GET", f"/api/patients/{pid}/timeline"))
    assert [w["key"] for w in timeline["windows"]] == ["T1", "T2", "T3"], timeline
    step("frise de la grossesse")
    growth = json.loads(api("GET", f"/api/patients/{pid}/growth"))
    assert len(growth["points"]) == 1 and growth["reference"], growth
    step("courbe de croissance")
    pdf = api("GET", f"/api/patients/{pid}/exams/{exam['id']}/report.pdf")
    assert pdf[:4] == b"%PDF"
    step(f"compte rendu PDF ({len(pdf) // 1024} Ko)")

    body, content_type = multipart({"force_head": "false"}, "echo.png", tiny_png())
    status, data = request("POST", API + "/api/analyze", body, {"Content-Type": content_type})
    expected = 503 if not health["models"] else 200
    assert status == expected, f"analyse : HTTP {status} au lieu de {expected} : {data[:200]!r}"
    step("analyse d'image : " + ("aucun modèle, message explicite (503)" if status == 503 else "résultat reçu"))

    stats = json.loads(api("GET", "/api/stats?days=7"))
    assert stats["totals"]["requests"] > 0 and stats["review"]["validated"] >= 2, stats["totals"]
    step(f"tableau de bord : {stats['totals']['requests']} requêtes, p95 {stats['latency']['p95_ms']} ms")
    api("DELETE", f"/api/patients/{pid}", expected=204)
    api("GET", f"/api/patients/{pid}", expected=404)
    step("patiente supprimée")

    for _ in range(30):  # l'interface peut finir de démarrer
        status, data = request("GET", UI + "/_stcore/health")
        if status == 200 and data.strip() == b"ok":
            break
        time.sleep(2)
    else:
        raise AssertionError(f"interface Streamlit injoignable ({UI}/_stcore/health : HTTP {status})")
    status, page = request("GET", UI + "/")
    assert status == 200 and b"<html" in page.lower(), status
    status, font = request("GET", UI + "/app/static/fonts/AtkinsonHyperlegibleNext-Variable.woff2")
    assert status == 200 and font[:4] == b"wOF2", f"police non servie : HTTP {status}"
    step(f"interface Streamlit en ligne ({UI}), polices servies")
    print("Parcours de démonstration réussi.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
