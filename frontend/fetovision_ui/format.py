"""Formats français pour les dates, mesures et âges gestationnels."""
from __future__ import annotations

from datetime import date, datetime

DASH = "—"
NNBSP = " "  # espace fine insécable, séparateur de milliers en français

MEASURE_KINDS = ("hc", "bpd", "ofd", "ac", "fl")
EXAM_FORM_KINDS = ("hc", "bpd", "ac", "fl")  # saisie manuelle ; le DFO vient de l'analyse d'image
MEASURE_LABELS = {"hc": "PC", "bpd": "BIP", "ofd": "DFO", "ac": "PA", "fl": "LF"}
MEASURE_NAMES = {
    "hc": "Périmètre céphalique",
    "bpd": "Diamètre bipariétal",
    "ofd": "Diamètre fronto-occipital",
    "ac": "Périmètre abdominal",
    "fl": "Longueur fémorale",
}
PLANE_FR = {
    "Fetal abdomen": "Abdomen fœtal",
    "Fetal brain": "Cerveau fœtal",
    "Fetal femur": "Fémur fœtal",
    "Fetal thorax": "Thorax fœtal",
    "Maternal cervix": "Col maternel",
    "Other": "Autre",
}


def _number(value: float, decimals: int) -> str:
    text = f"{value:,.{decimals}f}"  # 3,254.5
    return text.replace(",", NNBSP).replace(".", ",")


def format_date(value: str | date | datetime | None) -> str:
    """'2026-06-01' -> '01/06/2026' (sans conversion de fuseau horaire)."""
    if not value:
        return DASH
    iso = value.isoformat() if isinstance(value, (date, datetime)) else str(value)
    year, month, day = iso[:10].split("-")
    return f"{day}/{month}/{year}"


def parse_date(value: str | date | None) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def mm(value: float | None) -> str:
    return DASH if value is None else f"{_number(value, 1)} mm"


def grams(value: float | None) -> str:
    return DASH if value is None else f"{_number(value, 0)} g"


def percentile(value: float | None) -> str:
    return DASH if value is None else f"p{round(value)}"


def percent(value: float | None) -> str:
    return DASH if value is None else f"{round(value * 100)} %"


def ga_label(weeks: float | None) -> str:
    """22.43 -> '22 SA + 3 j' (même règle que fetovision_core.clinical.format_ga)."""
    if weeks is None:
        return DASH
    days = round(weeks * 7)
    return f"{days // 7} SA + {days % 7} j"


def parse_mm(text: str | None) -> float | None:
    """Saisie utilisateur '123,4' ou '123.4' -> 123.4 ; vide -> None ; invalide -> ValueError."""
    if text is None or not str(text).strip():
        return None
    value = float(str(text).strip().replace(",", ".").replace(" ", ""))
    if not 0 < value < 1000:
        raise ValueError("mesure hors limites (0 à 1000 mm)")
    return value


def plane_fr(label: str | None) -> str:
    return DASH if not label else PLANE_FR.get(label, label)


def exam_ga_label(exam: dict) -> str:
    """Terme de l'examen : d'après la DDR si elle est connue, sinon d'après la biométrie."""
    assessment = exam.get("assessment", {})
    reference = assessment.get("ga_reference_label")
    if reference and reference != DASH:
        return reference
    return ga_label(assessment.get("ga_biometry_weeks"))


def measurement_value(exam: dict, kind: str) -> str:
    for m in exam.get("measurements", []):
        if m["kind"] == kind:
            return mm(m["value_mm"]) + (" (IA)" if m.get("source") == "ia" else "")
    return DASH
