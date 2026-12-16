"""Formats français et courbe de croissance de l'interface."""
from __future__ import annotations

from datetime import date

import pytest

from fetovision_core.clinical import efw_reference_curve, format_ga
from fetovision_ui import charts, ui
from fetovision_ui.charts import growth_figure, growth_frames
from fetovision_ui.format import (DASH, classes_fr, count_of, decimal, exam_ga_label, format_date, format_datetime,
                                  ga_label, grams, measurement_value, mm, model_label, parse_date, parse_mm, percent,
                                  percentile, plane_fr)
from fetovision_ui.theme import PALETTES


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
    assert percentile(0.2) == "< p1" and percentile(99.6) == "> p99"  # jamais « p0 » ni « p100 »
    assert percent(0.874) == "87 %"
    assert decimal(284.46) == "284,5" and decimal(3254.4, 0) == "3\u202f254" and decimal(None) == DASH


def test_timestamps_follow_the_browser_offset():
    assert format_datetime("2026-12-16T09:05:00Z", -60) == "16/12/2026 10:05"  # UTC+1
    assert format_datetime("2026-12-16T09:05:00") == "16/12/2026 09:05" and format_datetime(None) == DASH
    assert model_label("2026-10-09T18:42:00") == "modèle du 09/10/2026" and model_label(None) == "modèle inconnu"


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
            "measurements": [{"kind": "hc", "value_mm": 190.0, "source": "ia", "status": "rejetee"},
                             {"kind": "hc", "value_mm": 200.0, "source": "ia"}, {"kind": "fl", "value_mm": 40.0}]}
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
        {"exam_id": 3, "exam_date": "2026-04-01", "ga_weeks": 28.0, "efw_g": 1100.0, "efw_percentile": 40.0,
         "provisional": True},
        {"exam_id": 2, "exam_date": "2026-01-01", "ga_weeks": None, "efw_g": None, "efw_percentile": None},
    ]}
    reference, points = growth_frames(growth)
    assert len(reference) == 29 and list(points["examen"]) == ["01/03/2026", "01/04/2026"]
    assert points.loc[0, "poids"] == "650 g" and points.loc[0, "percentile"] == "p48"
    for mode in ("dark", "light"):
        fig = growth_figure(growth, PALETTES[mode])
        names = [t.name for t in fig.data]
        assert names.count("p3 à p97") == 1 and "Médiane" in names and "Cette grossesse" in names
        patient = fig.data[-1]
        assert list(patient.marker.symbol) == ["circle", "circle-open"]  # point creux : mesures à valider
        assert patient.line.color == PALETTES[mode]["patient"]
        assert fig.layout.annotations[0].text == "1 100 g, p40".replace(" ", "\u202f", 1)


def test_growth_chart_without_points():
    reference, points = growth_frames({"reference": efw_reference_curve(14, 42), "points": []})
    assert points.empty
    assert growth_figure({"reference": [], "points": []}, PALETTES["dark"]).data == ()


def test_chart_palettes_and_labels():
    for pal in PALETTES.values():
        assert len(pal["series"]) == 6 and pal["patient"] != pal["series"][0]
    assert charts.ink_on("#f2b84b") == "#0b1418" and charts.ink_on("#0b7a75") == "#ffffff"
    stats = {"planes": [{"label": "Fetal brain", "count": 3}, {"label": "Sans classifieur", "count": 1}]}
    fig = charts.planes_figure(stats, PALETTES["light"])
    assert list(fig.data[0].labels) == ["Cerveau fœtal", "Sans classifieur de plans"]
    assert list(fig.data[0].marker.colors) == [PALETTES["light"]["series"][0], PALETTES["light"]["neutral"]]


def test_html_components_escape_text():
    assert "&lt;script&gt;" in ui.who("<script>", "détail")
    readout = ui.readout("PC", "284,5", status="corrigee", was="280,0 mm", meta="revue par dr@emsi.ma",
                         show_status=True)
    assert 'data-status="corrigee"' in readout and "Corrigée" in readout and "fv-readout__was" in readout
    assert ui.growth_chip({"code": "sga", "label": "PAG"}) and ui.growth_chip({"code": "unknown"}) == ""
    assert ui.initials("Dr Sara Amrani") == "SA" and ui.initials("poste-local") == "PL"
    timeline = ui.timeline({"lmp_date": "2026-06-01", "ga_today_weeks": 21.0, "trimesters": [
        {"key": "T1", "label": "1er trimestre", "start_weeks": 0, "end_weeks": 14}], "windows": [
        {"key": "T2", "label": "Échographie du 2e trimestre", "start_weeks": 20, "end_weeks": 25,
         "status": "en_cours", "exam_ids": []}], "exams": [{"id": 1, "exam_date": "2026-08-24", "ga_weeks": 12.0}]})
    assert "Aujourd'hui <b>21 SA + 0 j</b>" in timeline and "du 19/10/2026 au 22/11/2026" in timeline
    assert "À faire maintenant" in timeline and 'style="left:28.57%"' in timeline
