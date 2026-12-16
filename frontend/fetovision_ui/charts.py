"""Graphiques Plotly (séance 5) : courbe de croissance et tableau de bord.

Les couleurs viennent de theme.PALETTES (vérifiées pour chacun des deux fonds) ; Streamlit
applique le reste du thème (police, axes) avec st.plotly_chart(..., theme="streamlit").
Règles suivies : un seul axe des ordonnées par graphique, légende dès deux séries, couleur
attachée à l'entité (le même plan garde la même couleur), états toujours nommés.
"""
from __future__ import annotations

import pandas as pd
import plotly.graph_objects as go

from .format import format_date, ga_label, grams, percentile, plane_fr

GA_RANGE = (14, 42)
CONFIG = {"displayModeBar": False, "locale": "fr"}
PLANE_ORDER = ["Fetal brain", "Fetal abdomen", "Fetal femur", "Fetal thorax", "Maternal cervix", "Other"]
REVIEW = [("validated", "Validées telles quelles", "ok"), ("corrected", "Corrigées", "info"),
          ("rejected", "Rejetées", "alert"), ("pending", "À valider", "wait")]
STAGES = {"decode": "Décodage de l'image", "planes": "Plan (M1)", "segmentation": "Contours (M2, M3)",
          "render": "Dessin des calques"}


def ink_on(fill: str) -> str:
    """Texte lisible sur une couleur de remplissage : blanc sur les couleurs foncées, encre sinon."""
    r, g, b = (int(fill.lstrip("#")[i:i + 2], 16) for i in (0, 2, 4))
    return "#0b1418" if 0.299 * r + 0.587 * g + 0.114 * b > 150 else "#ffffff"


def _layout(fig: go.Figure, pal: dict, height: int, **extra) -> go.Figure:
    fig.update_layout(height=height, margin=dict(l=8, r=8, t=8, b=8), separators=", ",
                      paper_bgcolor="rgba(0,0,0,0)", plot_bgcolor="rgba(0,0,0,0)",
                      legend=dict(orientation="h", yanchor="bottom", y=1.02, xanchor="left", x=0, title=None),
                      hoverlabel=dict(font_size=13), **extra)
    fig.update_xaxes(gridcolor=pal["grid"], zeroline=False)
    fig.update_yaxes(gridcolor=pal["grid"], zeroline=False)
    return fig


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
        "provisoire": bool(p.get("provisional")),
    } for p in rows], columns=["ga_weeks", "efw_g", "examen", "terme", "poids", "percentile", "provisoire"])
    return reference, points


def growth_figure(growth: dict, pal: dict) -> go.Figure:
    """Poids fœtal estimé de la patiente sur les percentiles de Hadlock (bandes p3-p97 et p10-p90)."""
    reference, points = growth_frames(growth)
    fig = go.Figure()
    if not reference.empty:
        x = reference["ga_weeks"]
        for low, high, color, name in (("p3", "p97", pal["band_outer"], "p3 à p97"),
                                       ("p10", "p90", pal["band_inner"], "p10 à p90")):
            fig.add_trace(go.Scatter(x=x, y=reference[low], mode="lines", line=dict(width=0), hoverinfo="skip",
                                     showlegend=False))
            fig.add_trace(go.Scatter(x=x, y=reference[high], mode="lines", line=dict(width=0), fill="tonexty",
                                     fillcolor=color, name=name, hoverinfo="skip"))
        fig.add_trace(go.Scatter(x=x, y=reference["p50"], mode="lines", name="Médiane",
                                 line=dict(color=pal["median"], width=1.6),
                                 hovertemplate="%{x} SA : médiane %{y:,.0f} g<extra></extra>"))
    if not points.empty:
        symbols = ["circle-open" if p else "circle" for p in points["provisoire"]]
        status = ["mesures de l'IA à valider" if p else "mesures validées" for p in points["provisoire"]]
        fig.add_trace(go.Scatter(
            x=points["ga_weeks"], y=points["efw_g"], mode="lines+markers", name="Cette grossesse",
            line=dict(color=pal["patient"], width=2),
            marker=dict(size=11, color=pal["patient"], symbol=symbols, line=dict(width=2, color=pal["patient"])),
            customdata=list(zip(points["examen"], points["terme"], points["poids"], points["percentile"], status)),
            hovertemplate=("<b>Examen du %{customdata[0]}</b><br>%{customdata[1]}<br>EPF %{customdata[2]}, "
                           "%{customdata[3]}<br>%{customdata[4]}<extra></extra>")))
        last = points.iloc[-1]
        fig.add_annotation(x=last["ga_weeks"], y=last["efw_g"], text=f"{last['poids']}, {last['percentile']}",
                           showarrow=False, xanchor="left", xshift=10, yshift=12, font=dict(color=pal["ink"], size=13))
    _layout(fig, pal, 360, hovermode="closest")
    fig.update_xaxes(title="Âge gestationnel (SA)", range=list(GA_RANGE), dtick=4)
    fig.update_yaxes(title="Poids fœtal estimé (g)", rangemode="tozero")
    return fig


def activity_figure(stats: dict, pal: dict) -> go.Figure:
    """Requêtes par jour : réussies (ou refusées par l'API) et erreurs du serveur, empilées."""
    days = [format_date(d["day"])[:5] for d in stats["requests_per_day"]]
    errors = [d["errors"] for d in stats["requests_per_day"]]
    served = [d["count"] - d["errors"] for d in stats["requests_per_day"]]
    fig = go.Figure([
        go.Bar(x=days, y=served, name="Traitées", marker_color=pal["series"][0],
               hovertemplate="%{x} : %{y} requête(s) traitée(s)<extra></extra>"),
        go.Bar(x=days, y=errors, name="Erreurs du serveur (5xx)", marker_color=pal["alert"],
               hovertemplate="%{x} : %{y} erreur(s) du serveur<extra></extra>"),
    ])
    _layout(fig, pal, 260, barmode="stack", bargap=0.35)
    fig.update_layout(legend_traceorder="normal")
    fig.update_yaxes(title="Requêtes", rangemode="tozero")
    fig.update_traces(marker_line_width=0)
    return fig


def latency_figure(stats: dict, pal: dict) -> go.Figure:
    """Temps de réponse p50 et p95 des routes les plus appelées (ms)."""
    routes = list(reversed(stats["routes"]))
    labels = [f"{r['method']} {r['route'].removeprefix('/api')}" for r in routes]
    fig = go.Figure([
        go.Bar(y=labels, x=[r["p50_ms"] for r in routes], orientation="h", name="Médiane (p50)",
               marker_color=pal["series"][0], customdata=[r["count"] for r in routes],
               hovertemplate="%{y}<br>p50 : %{x:.0f} ms (%{customdata} appels)<extra></extra>"),
        go.Bar(y=labels, x=[r["p95_ms"] for r in routes], orientation="h", name="95 % des appels (p95)",
               marker_color=pal["series"][1], hovertemplate="%{y}<br>p95 : %{x:.0f} ms<extra></extra>"),
    ])
    _layout(fig, pal, max(220, 46 * len(routes) + 70), barmode="group", bargap=0.3)
    fig.update_layout(legend_traceorder="normal")
    # échelle logarithmique : l'analyse d'image (secondes) écraserait sinon les autres routes (millisecondes)
    fig.update_xaxes(title="Temps de réponse (ms, échelle log.)", type="log", dtick=1)  # 1, 10, 100, 1000 ms
    fig.update_yaxes(automargin=True, tickfont=dict(family="Atkinson Hyperlegible Mono, monospace", size=12))
    return fig


def planes_figure(stats: dict, pal: dict) -> go.Figure:
    """Plans reconnus par M1 : anneau (chaque plan garde sa couleur, quel que soit son rang)."""
    counts = {s["label"]: s["count"] for s in stats["planes"]}
    labels = [p for p in PLANE_ORDER if p in counts] + [p for p in counts if p not in PLANE_ORDER]
    colors = [pal["series"][PLANE_ORDER.index(p)] if p in PLANE_ORDER else pal["neutral"] for p in labels]
    names = [plane_fr(p) if p in PLANE_ORDER else "Sans classifieur de plans" for p in labels]
    fig = go.Figure(go.Pie(labels=names, values=[counts[p] for p in labels], hole=0.4, sort=False,
                           marker=dict(colors=colors, line=dict(color=pal["grid"], width=1)),
                           textinfo="percent", insidetextfont=dict(color=[ink_on(c) for c in colors]),
                           hovertemplate="%{label} : %{value} analyse(s)<extra></extra>"))
    _layout(fig, pal, 300)
    fig.update_layout(legend=dict(orientation="v", y=0.5, yanchor="middle", x=1.02, xanchor="left"))
    return fig


def review_figure(stats: dict, pal: dict) -> go.Figure:
    """Décisions des médecins sur les mesures proposées par l'IA (chaque état nommé)."""
    review = stats["review"]
    rows = [(label, review.get(key, 0), pal[tone]) for key, label, tone in REVIEW]
    fig = go.Figure(go.Bar(y=[r[0] for r in reversed(rows)], x=[r[1] for r in reversed(rows)], orientation="h",
                           marker_color=[r[2] for r in reversed(rows)], text=[r[1] for r in reversed(rows)],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y} : %{x} mesure(s)<extra></extra>"))
    _layout(fig, pal, 220, showlegend=False, bargap=0.35)
    fig.update_layout(margin=dict(l=8, r=40, t=8, b=8))
    fig.update_xaxes(title="Mesures proposées par l'IA", rangemode="tozero")
    return fig


def stages_figure(stats: dict, pal: dict) -> go.Figure:
    """Durée moyenne de chaque étape d'une analyse (ms)."""
    stages = [(STAGES[k], stats["stages_ms"][k]) for k in STAGES if k in stats["stages_ms"]]
    fig = go.Figure(go.Bar(y=[s[0] for s in reversed(stages)], x=[s[1] for s in reversed(stages)], orientation="h",
                           marker_color=pal["series"][2], text=[f"{s[1]:.0f} ms" for s in reversed(stages)],
                           textposition="outside", cliponaxis=False,
                           hovertemplate="%{y} : %{x:.0f} ms en moyenne<extra></extra>"))
    _layout(fig, pal, 220, showlegend=False, bargap=0.35)
    fig.update_layout(margin=dict(l=8, r=64, t=8, b=8))
    fig.update_xaxes(title="Durée moyenne (ms)", rangemode="tozero")
    return fig


def plane_probabilities_figure(plane: dict, pal: dict) -> go.Figure:
    """Probabilité de chaque plan pour l'image analysée (le plan retenu en couleur d'accent)."""
    items = sorted(plane["probabilities"].items(), key=lambda kv: kv[1])
    colors = [pal["accent"] if label == plane["label"] else pal["neutral"] for label, _ in items]
    fig = go.Figure(go.Bar(y=[plane_fr(k) for k, _ in items], x=[v for _, v in items], orientation="h",
                           marker_color=colors, text=[f"{v * 100:.0f} %" for _, v in items], textposition="outside",
                           cliponaxis=False, hovertemplate="%{y} : %{x:.1%}<extra></extra>"))
    _layout(fig, pal, 34 * len(items) + 40, showlegend=False, bargap=0.3)
    fig.update_xaxes(range=[0, 1.15], tickformat=".0%", showgrid=False, showticklabels=False)
    return fig
