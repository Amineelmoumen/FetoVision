"""Les formules cliniques doivent retrouver les valeurs publiées par Hadlock."""
from datetime import date

import pytest

from fetovision_core import clinical as c


@pytest.mark.parametrize("ga, expected_g", [(20, 331), (30, 1559), (40, 3619)])
def test_hadlock_1991_median_weight(ga, expected_g):
    # Valeurs du 50e percentile de la table de Hadlock (Radiology 1991)
    assert c.hadlock_efw_median(ga) == pytest.approx(expected_g, abs=3)


def test_p10_at_40_weeks_matches_table():
    p10 = c.efw_reference_curve(40, 40)[0]["p10"]
    assert p10 == pytest.approx(3029, abs=10)


def test_percentile_of_median_is_50():
    assert c.efw_percentile(c.hadlock_efw_median(32), 32) == pytest.approx(50, abs=0.01)


def test_percentile_outside_domain_is_none():
    assert c.efw_percentile(500, 8) is None


def test_ga_from_hc_mid_pregnancy():
    # PC de 175 mm ~ 20 SA
    assert c.ga_from_hc(175) == pytest.approx(20.0, abs=0.1)


def test_ga_formulas_at_term_are_consistent():
    estimates = [c.ga_from_hc(330), c.ga_from_bpd(93), c.ga_from_ac(340), c.ga_from_fl(73)]
    assert all(37 < g < 39 for g in estimates)


def test_efw_formulas_at_term():
    w3, name3 = c.efw_hadlock(hc_mm=330, ac_mm=340, fl_mm=73)
    w4, name4 = c.efw_hadlock(hc_mm=330, ac_mm=340, fl_mm=73, bpd_mm=93)
    w2, name2 = c.efw_hadlock(ac_mm=340, fl_mm=73)
    assert w3 == pytest.approx(3254, abs=10) and "III" in name3
    assert w4 == pytest.approx(3291, abs=10) and "IV" in name4
    assert w2 == pytest.approx(3323, abs=10) and "II" in name2
    assert c.efw_hadlock(hc_mm=330) is None  # PA et LF indispensables


def test_growth_categories():
    assert c.growth_category(2)["code"] == "sga_severe"
    assert c.growth_category(8)["code"] == "sga"
    assert c.growth_category(50)["code"] == "normal"
    assert c.growth_category(95)["code"] == "lga"
    assert c.growth_category(None)["code"] == "unknown"


def test_ga_from_lmp_and_format():
    ga = c.ga_from_lmp(date(2026, 1, 1), date(2026, 6, 1))
    assert c.format_ga(ga) == "21 SA + 4 j"


def test_assess_exam_uses_reference_ga():
    res = c.assess_exam({"hc": 330, "ac": 340, "fl": 73}, ga_reference_weeks=38.0)
    assert res["efw_g"] == pytest.approx(3254, abs=10)
    assert 10 < res["efw_percentile"] < 90
    assert res["growth"]["code"] == "normal"
