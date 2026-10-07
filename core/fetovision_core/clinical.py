"""Formules cliniques de référence pour le suivi de la croissance fœtale.

AVERTISSEMENT : aide à la décision uniquement. Toute interprétation doit être
validée par un médecin ; ces formules ne remplacent pas l'avis clinique.

Conventions : âge gestationnel (AG) en semaines d'aménorrhée (SA), mesures
biométriques en millimètres, poids en grammes.

Références
----------
- Hadlock FP, Deter RL, Harrist RB, Park SK. Estimating fetal age: computer-assisted
  analysis of multiple fetal growth parameters. Radiology 1984;152:497-501.
  -> AG à partir du PC, du BIP, du PA et de la LF.
- Hadlock FP, Harrist RB, Sharman RS, Deter RL, Park SK. Estimation of fetal weight
  with the use of head, body, and femur measurements. Am J Obstet Gynecol
  1985;151:333-337. -> poids fœtal estimé (EPF / EFW).
- Hadlock FP, Harrist RB, Martinez-Poyer J. In utero analysis of fetal growth:
  a sonographic weight standard. Radiology 1991;181:129-133.
  -> courbe de référence du poids (médiane, écart-type = 12,7 % de la médiane).
"""
from __future__ import annotations

import math
from datetime import date

# Écart-type relatif du poids fœtal autour de la médiane (Hadlock 1991)
EFW_SD_FRACTION = 0.127
# Quantiles de la loi normale utilisés pour les courbes de référence
Z_SCORES = {"p3": -1.8808, "p10": -1.2816, "p50": 0.0, "p90": 1.2816, "p97": 1.8808}
# Domaine de validité retenu pour les percentiles (SA)
GA_MIN, GA_MAX = 10.0, 42.0


def _cm(mm: float) -> float:
    return mm / 10.0


# ---------------------------------------------------------------------------
# Âge gestationnel
# ---------------------------------------------------------------------------
def ga_from_hc(hc_mm: float) -> float:
    """AG (SA) à partir du périmètre céphalique (Hadlock 1984)."""
    hc = _cm(hc_mm)
    return 8.96 + 0.540 * hc + 0.0003 * hc ** 3


def ga_from_bpd(bpd_mm: float) -> float:
    """AG (SA) à partir du diamètre bipariétal (Hadlock 1984)."""
    bpd = _cm(bpd_mm)
    return 9.54 + 1.482 * bpd + 0.1676 * bpd ** 2


def ga_from_ac(ac_mm: float) -> float:
    """AG (SA) à partir du périmètre abdominal (Hadlock 1984)."""
    ac = _cm(ac_mm)
    return 8.14 + 0.753 * ac + 0.0036 * ac ** 2


def ga_from_fl(fl_mm: float) -> float:
    """AG (SA) à partir de la longueur fémorale (Hadlock 1984)."""
    fl = _cm(fl_mm)
    return 10.35 + 2.460 * fl + 0.170 * fl ** 2


def ga_from_biometry(hc_mm: float | None = None, bpd_mm: float | None = None,
                     ac_mm: float | None = None, fl_mm: float | None = None) -> float | None:
    """Moyenne des AG estimés par chaque mesure disponible."""
    estimates = [f(v) for f, v in ((ga_from_hc, hc_mm), (ga_from_bpd, bpd_mm),
                                   (ga_from_ac, ac_mm), (ga_from_fl, fl_mm)) if v]
    return sum(estimates) / len(estimates) if estimates else None


def ga_from_lmp(lmp: date, on: date) -> float:
    """AG (SA) à partir de la date des dernières règles (DDR)."""
    return (on - lmp).days / 7.0


def format_ga(weeks: float | None) -> str:
    """Formate un AG : 22.43 -> '22 SA + 3 j'."""
    if weeks is None:
        return "—"
    total_days = int(round(weeks * 7))
    return f"{total_days // 7} SA + {total_days % 7} j"


# ---------------------------------------------------------------------------
# Poids fœtal estimé (EPF / EFW)
# ---------------------------------------------------------------------------
def efw_hadlock(*, hc_mm: float | None = None, ac_mm: float | None = None,
                fl_mm: float | None = None, bpd_mm: float | None = None) -> tuple[float, str] | None:
    """Poids fœtal estimé (g) avec la formule de Hadlock adaptée aux mesures disponibles.

    Le PA et la LF sont indispensables. Renvoie (poids_g, nom_de_formule) ou None.
    """
    if not ac_mm or not fl_mm:
        return None
    ac, fl = _cm(ac_mm), _cm(fl_mm)
    if hc_mm and bpd_mm:
        hc, bpd = _cm(hc_mm), _cm(bpd_mm)
        log10_w = (1.3596 - 0.00386 * ac * fl + 0.0064 * hc + 0.00061 * bpd * ac
                   + 0.0424 * ac + 0.174 * fl)
        name = "Hadlock IV (BIP, PC, PA, LF)"
    elif hc_mm:
        hc = _cm(hc_mm)
        log10_w = 1.326 - 0.00326 * ac * fl + 0.0107 * hc + 0.0438 * ac + 0.158 * fl
        name = "Hadlock III (PC, PA, LF)"
    elif bpd_mm:
        bpd = _cm(bpd_mm)
        log10_w = 1.335 - 0.0034 * ac * fl + 0.0316 * bpd + 0.0457 * ac + 0.1623 * fl
        name = "Hadlock I (BIP, PA, LF)"
    else:
        log10_w = 1.304 + 0.05281 * ac + 0.1938 * fl - 0.004 * ac * fl
        name = "Hadlock II (PA, LF)"
    return 10 ** log10_w, name


def hadlock_efw_median(ga_weeks: float) -> float:
    """Poids médian (g) attendu à un AG donné (Hadlock 1991)."""
    return math.exp(0.578 + 0.332 * ga_weeks - 0.00354 * ga_weeks ** 2)


def efw_percentile(efw_g: float, ga_weeks: float) -> float | None:
    """Percentile du poids estimé pour l'AG de référence (0-100).

    IMPORTANT : ga_weeks doit venir de la datation de la grossesse (DDR ou
    échographie du 1er trimestre), PAS des mesures du même examen (raisonnement
    circulaire qui masquerait un retard de croissance).
    """
    if ga_weeks is None or not (GA_MIN <= ga_weeks <= GA_MAX):
        return None
    median = hadlock_efw_median(ga_weeks)
    z = (efw_g - median) / (EFW_SD_FRACTION * median)
    return 100.0 * 0.5 * (1.0 + math.erf(z / math.sqrt(2.0)))


def efw_reference_curve(ga_from: int = 14, ga_to: int = 42) -> list[dict]:
    """Courbes de référence p3/p10/p50/p90/p97 du poids fœtal (pour les graphiques)."""
    rows = []
    for ga in range(ga_from, ga_to + 1):
        median = hadlock_efw_median(ga)
        row = {"ga_weeks": ga}
        for name, z in Z_SCORES.items():
            row[name] = round(median * (1 + z * EFW_SD_FRACTION), 1)
        rows.append(row)
    return rows


def growth_category(percentile: float | None) -> dict:
    """Interprétation indicative du percentile de poids."""
    if percentile is None:
        return {"code": "unknown", "label": "Indéterminé (AG de référence manquant ou hors domaine)",
                "alert": False}
    if percentile < 3:
        return {"code": "sga_severe", "label": "PAG sévère (< p3) : suspicion de RCIU, avis médical",
                "alert": True}
    if percentile < 10:
        return {"code": "sga", "label": "PAG (< p10) : surveillance de la croissance renforcée",
                "alert": True}
    if percentile > 90:
        return {"code": "lga", "label": "GAG (> p90) : suspicion de macrosomie", "alert": True}
    return {"code": "normal", "label": "Croissance dans les normes (p10 - p90)", "alert": False}


def assess_exam(measures_mm: dict[str, float | None], ga_reference_weeks: float | None) -> dict:
    """Synthèse d'un examen : AG biométrique, EPF, percentile et interprétation.

    measures_mm : dictionnaire avec les clés optionnelles hc, bpd, ac, fl (en mm).
    """
    hc, bpd, ac, fl = (measures_mm.get(k) for k in ("hc", "bpd", "ac", "fl"))
    efw = efw_hadlock(hc_mm=hc, ac_mm=ac, fl_mm=fl, bpd_mm=bpd)
    ga_bio = ga_from_biometry(hc, bpd, ac, fl)
    percentile = efw_percentile(efw[0], ga_reference_weeks) if efw and ga_reference_weeks else None
    return {
        "ga_reference_weeks": ga_reference_weeks,
        "ga_reference_label": format_ga(ga_reference_weeks),
        "ga_biometry_weeks": ga_bio,
        "ga_biometry_label": format_ga(ga_bio),
        "efw_g": efw[0] if efw else None,
        "efw_formula": efw[1] if efw else None,
        "efw_percentile": percentile,
        "growth": growth_category(percentile),
    }
