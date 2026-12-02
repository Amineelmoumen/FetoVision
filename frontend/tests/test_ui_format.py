"""Formats français et courbe de croissance de l'interface."""
from __future__ import annotations

from datetime import date

import pytest

from fetovision_core.clinical import efw_reference_curve, format_ga
from fetovision_ui.charts import growth_chart, growth_frames
from fetovision_ui.format import (DASH, classes_fr, count_of, exam_ga_label, format_date, ga_label, grams,
                                  measurement_value, mm, parse_date, parse_mm, percent, percentile, plane_fr)


def test_dates():
    assert format_date("2026-06-01") == "01/06/2026"
    assert format_date("2026-06-01T23:59:00") == "01/06/2026"  # pas de décalage de fuseau
    assert format_date(date(2026, 1, 9)) == "09/01/2026"
    assert format_date(None) == DASH
    assert parse_date("2026-06-01") == date(2026, 6, 1) and parse_date(None) is None


def test_numbers_use_french_conventions():
    assert mm(330) == "330,0 mm" and mm(92.46) == "92,5 mm" and mm(None) == DASH
    assert grams(3254.4) == "3 254 g" and grams(None) == DASH
    assert percentile(9.6) == "p10" and percentile(None) == DASH
    assert percent(0.874) == "87 %"


@pytest.mark.parametrize("weeks", [0, 12.0, 22.43, 27.99, 38.0, 40.5, 41.93])
def test_gestational_age_matches_the_api(weeks):
    assert ga_label(weeks) == format_ga(weeks)
    assert ga_label(None) == format_ga(None) == DASH


@pytest.mark.parametrize("text, value", [("123,4", 123.4), ("92.5", 92.5), (" 73 ", 73.0), ("", None), (None, None)])
def test_parse_mm_accepts_french_input(text, value):
    assert parse_mm(text) == value


@pytest.mark.parametrize("text", ["abc", "0", "-5", "1200", "12,3,4"])
def test_parse_mm_rejects_invalid_input(text):
    with pytest.raises(ValueError):
        parse_mm(text)


def test_exam_labels():
    exam = {"assessment": {"ga_reference_label": DASH, "ga_biometry_weeks": 22.43},
            "measurements": [{"kind": "hc", "value_mm": 200.0, "source": "ia"}, {"kind": "fl", "value_mm": 40.0}]}
    assert exam_ga_label(exam) == "22 SA + 3 j"
    exam["assessment"]["ga_reference_label"] = "22 SA + 1 j"
    assert exam_ga_label(exam) == "22 SA + 1 j"
    assert measurement_value(exam, "hc") == "200,0 mm (IA)"
    assert measurement_value(exam, "fl") == "40,0 mm" and measurement_value(exam, "ac") == DASH
    assert plane_fr("Fetal brain") == "Cerveau fœtal" and plane_fr("Inconnu") == "Inconnu" and plane_fr(None) == DASH


def test_counts_and_class_names():
    assert count_of(0, "examens") == "0 examen" and count_of(1, "patientes") == "1 patiente"
    assert count_of(12400, "images") == "12\u202f400 images"
    assert count_of(1, "cas") == "1 cas" and count_of(300, "cas") == "300 cas"
    assert classes_fr(["fond", "cerveau", "csp", "ventricules"]) == "cerveau, CSP, ventricules"
    assert classes_fr(["fond", "abdomen_optimal", "abdomen_sous_optimal"]) == \
        "abdomen (coupe optimale), abdomen (coupe sous-optimale)"
    assert classes_fr(["Fetal brain", "Other"]).startswith("Cerveau fœtal") and classes_fr(None) == DASH


def test_growth_chart_from_api_payload():
    growth = {"patient_id": 1, "reference": efw_reference_curve(14, 42), "points": [
        {"exam_id": 1, "exam_date": "2026-03-01", "ga_weeks": 24.0, "efw_g": 650.0, "efw_percentile": 48.0},
        {"exam_id": 2, "exam_date": "2026-01-01", "ga_weeks": None, "efw_g": None, "efw_percentile": None},
    ]}
    reference, points = growth_frames(growth)
    assert len(reference) == 29 and list(points["examen"]) == ["01/03/2026"]
    assert points.loc[0, "poids"] == "650 g" and points.loc[0, "percentile"] == "p48"
    spec = growth_chart(growth).to_dict()
    assert len(spec["layer"]) == 6


def test_growth_chart_without_points():
    reference, points = growth_frames({"reference": efw_reference_curve(14, 42), "points": []})
    assert points.empty
    assert growth_chart({"reference": [], "points": []}).to_dict()["layer"]
