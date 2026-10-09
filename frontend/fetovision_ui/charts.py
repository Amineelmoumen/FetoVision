"""Courbe de croissance : poids fœtal estimé de la patiente sur les percentiles de Hadlock (1991)."""
from __future__ import annotations

import altair as alt
import pandas as pd

from .format import format_date, ga_label, grams, percentile

TEAL = "#0f6e6a"
INK = "#1b2a2f"
GA_DOMAIN = (14, 42)


def growth_frames(growth: dict) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(courbe de référence, points de la patiente) à partir de GET /api/patients/{id}/growth."""
    reference = pd.DataFrame(growth.get("reference", []), columns=["ga_weeks", "p3", "p10", "p50", "p90", "p97"])
    rows = [p for p in growth.get("points", []) if p.get("ga_weeks") is not None and p.get("efw_g") is not None]
    points = pd.DataFrame([{
        "ga_weeks": p["ga_weeks"],
        "efw_g": p["efw_g"],
        "examen": format_date(p["exam_date"]),
        "terme": ga_label(p["ga_weeks"]),
        "poids": grams(p["efw_g"]),
        "percentile": percentile(p.get("efw_percentile")),
    } for p in rows], columns=["ga_weeks", "efw_g", "examen", "terme", "poids", "percentile"])
    return reference, points


def growth_chart(growth: dict) -> alt.LayerChart:
    reference, points = growth_frames(growth)
    x = alt.X("ga_weeks:Q", title="Âge gestationnel", scale=alt.Scale(domain=GA_DOMAIN),
              axis=alt.Axis(values=list(range(14, 43, 4)), labelExpr="datum.value + ' SA'"))
    # graduations à la française : « 3 000 g » (Vega-Lite formate en anglais par défaut)
    y_axis = alt.Axis(labelExpr="replace(format(datum.value, ',d'), ',', ' ') + ' g'")
    base = alt.Chart(reference)
    band = base.mark_area(opacity=0.15, color=TEAL).encode(
        x=x, y=alt.Y("p10:Q", title="Poids fœtal estimé", axis=y_axis), y2="p90:Q")
    median = base.mark_line(color=TEAL, strokeWidth=1.5).encode(x=x, y="p50:Q")
    extremes = [base.mark_line(color=TEAL, strokeDash=[4, 4], strokeWidth=1).encode(x=x, y=f"{p}:Q")
                for p in ("p3", "p97")]
    patient = alt.Chart(points).encode(
        x=x, y="efw_g:Q",
        tooltip=[alt.Tooltip("examen:N", title="Examen"), alt.Tooltip("terme:N", title="Terme"),
                 alt.Tooltip("poids:N", title="EPF"), alt.Tooltip("percentile:N", title="Percentile")])
    layers = [band, median, *extremes, patient.mark_line(color=INK), patient.mark_point(color=INK, filled=True,
                                                                                      size=60)]
    return alt.layer(*layers).properties(height=320)
