"""Frise de la grossesse : trimestres et échographies recommandées (en semaines d'aménorrhée, SA).

Repères du suivi prénatal (recommandations françaises, reprises au Maroc) : une échographie
par trimestre, à 11-13 SA + 6 j, 20-24 SA + 6 j (idéalement 22 SA) et 30-34 SA + 6 j
(idéalement 32 SA). Indicatif : le calendrier réel reste décidé par le médecin.
"""
from __future__ import annotations

TERM_WEEKS = 41.0
TRIMESTERS = [
    {"key": "T1", "label": "1er trimestre", "start_weeks": 0.0, "end_weeks": 14.0},
    {"key": "T2", "label": "2e trimestre", "start_weeks": 14.0, "end_weeks": 28.0},
    {"key": "T3", "label": "3e trimestre", "start_weeks": 28.0, "end_weeks": TERM_WEEKS},
]
WINDOWS = [
    ("T1", "Échographie du 1er trimestre", 11.0, 14.0),
    ("T2", "Échographie du 2e trimestre (morphologique)", 20.0, 25.0),
    ("T3", "Échographie du 3e trimestre", 30.0, 35.0),
]
SOON_WEEKS = 2.0  # une échographie « à venir » entre dans la file de travail deux semaines avant


def trimester(ga_weeks: float | None) -> int | None:
    if ga_weeks is None or not 0 <= ga_weeks <= 44:
        return None
    return 1 if ga_weeks < 14 else 2 if ga_weeks < 28 else 3


def windows(ga_today: float | None, exams: list[tuple[int, float | None]]) -> list[dict]:
    """État de chaque échographie recommandée ; `exams` : (identifiant, terme de l'examen en SA)."""
    found = []
    for key, label, start, end in WINDOWS:
        done = [exam_id for exam_id, ga in exams if ga is not None and start <= ga < end]
        if done:
            status = "faite"
        elif ga_today is None:
            status = "inconnue"
        elif ga_today < start:
            status = "a_venir"
        elif ga_today < end:
            status = "en_cours"
        else:
            status = "manquee"
        found.append({"key": key, "label": label, "start_weeks": start, "end_weeks": end, "status": status,
                      "exam_ids": done})
    return found


def next_window(items: list[dict]) -> dict | None:
    """Prochaine échographie à faire : celle en cours, sinon la prochaine à venir."""
    for wanted in ("en_cours", "a_venir"):
        for item in items:
            if item["status"] == wanted:
                return item
    return None


def is_due(item: dict | None, ga_today: float | None) -> bool:
    """À programmer maintenant : fenêtre en cours, ou qui s'ouvre dans moins de deux semaines."""
    if item is None or ga_today is None:
        return False
    return item["status"] == "en_cours" or (item["status"] == "a_venir"
                                            and item["start_weeks"] - ga_today <= SOON_WEEKS)
