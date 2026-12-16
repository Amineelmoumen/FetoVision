"""Formats français pour les dates, mesures et âges gestationnels."""
from __future__ import annotations

from datetime import date, datetime, timedelta, timezone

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


TARGETS = {"auto": "Automatique", "tete": "Tête", "abdomen": "Abdomen"}
TARGET_HELP = {
    "auto": "Selon le plan reconnu : tête sur un plan cérébral, abdomen sur un plan abdominal.",
    "tete": "Contour de la tête, PC, BIP et DFO, structures cérébrales si le modèle est installé.",
    "abdomen": "Contour de l'abdomen, PA et qualité de la coupe (optimale ou sous-optimale).",
}
# modèles attendus dans models/onnx : clé de l'API -> (nom affiché, module du cahier des charges, fichier)
MODELS = {
    "planes": ("Plans échographiques", "M1", "planes.onnx"),
    "head": ("Tête fœtale", "M2", "hc18_unet.onnx"),
    "structures": ("Structures cérébrales", "M2, M5", "structures_unet.onnx"),
    "abdomen": ("Abdomen fœtal", "M3", "abdomen_unet.onnx"),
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


def format_datetime(value: str | datetime | None, offset_minutes: int | None = None) -> str:
    """Horodatage de l'API (UTC) à l'heure du navigateur : `offset_minutes` vient de
    st.context.timezone_offset (-60 pour UTC+1). Sans décalage connu : heure UTC."""
    if not value:
        return DASH
    moment = value if isinstance(value, datetime) else datetime.fromisoformat(str(value).replace("Z", "+00:00"))
    if moment.tzinfo is None:
        moment = moment.replace(tzinfo=timezone.utc)
    moment = moment.astimezone(timezone(-timedelta(minutes=offset_minutes or 0)))
    return f"{moment:%d/%m/%Y %H:%M}"


def parse_date(value: str | date | None) -> date | None:
    if value is None or isinstance(value, date):
        return value
    return date.fromisoformat(str(value)[:10])


def mm(value: float | None) -> str:
    return DASH if value is None else f"{_number(value, 1)} mm"


def decimal(value: float | None, digits: int = 1) -> str:
    """Nombre à la française sans unité (lectures d'étrier) : 284.46 -> '284,5'."""
    return DASH if value is None else _number(value, digits)


def mm2(value: float | None) -> str:
    return DASH if value is None else f"{_number(value, 0)} mm²"


def count(value: int | float) -> str:
    """12400 -> '12 400' (séparateur de milliers français)."""
    return _number(value, 0)


INVARIABLE = {"cas"}


def count_of(value: int, plural: str) -> str:
    """« 1 examen », « 2 examens », « 12 400 images » : en français, 0 et 1 prennent le singulier."""
    word = plural[:-1] if value < 2 and plural.endswith("s") and plural not in INVARIABLE else plural
    return f"{count(value)} {word}"


def grams(value: float | None) -> str:
    return DASH if value is None else f"{_number(value, 0)} g"


def percentile(value: float | None) -> str:
    """9.6 -> 'p10' ; aux extrêmes, '< p1' et '> p99' plutôt qu'un trompeur 'p0'."""
    if value is None:
        return DASH
    if value < 1:
        return "< p1"
    if value > 99:
        return "> p99"
    return f"p{round(value)}"


def model_label(version: str | None) -> str:
    """Version d'un modèle (date d'export ISO) : 'modèle du 09/10/2026'."""
    if not version:
        return "modèle inconnu"
    if len(version) >= 10 and version[4] == "-" and version[7] == "-":
        return f"modèle du {format_date(version)}"
    return f"modèle {version}"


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


CLASS_FR = {"csp": "CSP", "abdomen_optimal": "abdomen (coupe optimale)",
            "abdomen_sous_optimal": "abdomen (coupe sous-optimale)"}


def classes_fr(classes: list[str] | None) -> str:
    """Classes d'un modèle, en français et sans le fond : « cerveau, CSP, ventricules »."""
    names = [PLANE_FR.get(c) or CLASS_FR.get(c, c.replace("_", " ")) for c in classes or [] if c != "fond"]
    return ", ".join(names) or DASH


def exam_ga_label(exam: dict) -> str:
    """Terme de l'examen : d'après la DDR si elle est connue, sinon d'après la biométrie."""
    assessment = exam.get("assessment", {})
    reference = assessment.get("ga_reference_label")
    if reference and reference != DASH:
        return reference
    return ga_label(assessment.get("ga_biometry_weeks"))


def current_measure(exam: dict, kind: str) -> dict | None:
    """La mesure prise en compte pour ce type (les mesures rejetées par le médecin sont ignorées)."""
    for m in exam.get("measurements", []):
        if m["kind"] == kind and m.get("status") != "rejetee":
            return m
    return None


def measurement_value(exam: dict, kind: str) -> str:
    m = current_measure(exam, kind)
    if m is None:
        return DASH
    return mm(m["value_mm"]) + (" (IA)" if m.get("source") == "ia" else "")


TRIMESTERS = {1: "1er trimestre", 2: "2e trimestre", 3: "3e trimestre"}
STATUS_LABELS = {"a_valider": "à valider", "validee": "validée", "corrigee": "corrigée", "rejetee": "rejetée"}
EVENT_LABELS = {"examen.cree": "Nouvel examen", "alerte.croissance": "Alerte de croissance", "test": "Test"}
DELIVERY_LABELS = {"envoye": "Envoyé", "echec": "Échec", "desactive": "Non envoyé (n8n non configuré)",
                   "en_attente": "En attente"}
