"""Tableau de bord : usage de l'API, temps de réponse, analyses d'IA et décisions des médecins.

Séance 1 (observabilité) et évaluation du projet : chaque chiffre vient de GET /api/stats,
calculé par l'API à partir de ses journaux (requêtes, analyses, mesures, automatisations).
"""
from __future__ import annotations

import streamlit as st

from fetovision_ui import charts, session, theme, ui
from fetovision_ui.api import ApiError
from fetovision_ui.format import DASH, MEASURE_LABELS, count, format_date, mm, percent, plane_fr

PERIODS = {"7 jours": 7, "30 jours": 30, "90 jours": 90}
METRICS = {"val_dice": "Dice (validation)", "test_dice": "Dice (test)", "val_macro_f1": "F1-macro (validation)",
           "test_macro_f1": "F1-macro (test)", "test_accuracy": "Exactitude (test)", "val_accuracy":
           "Exactitude (validation)", "hc_mae_mm": "Erreur moyenne du PC (mm)"}
MODULE_NAMES = {"planes": "M1 · plans", "head": "M2 · tête", "structures": "M2, M5 · structures",
                "abdomen": "M3 · abdomen"}

api = session.client()
title, period_box = st.columns([3, 2], vertical_alignment="bottom")
title.title("Tableau de bord")
title.caption("Comment l'application et ses modèles se comportent : chiffres calculés par l'API à partir de ses "
              "journaux.")
period = period_box.segmented_control("Période", list(PERIODS), default="7 jours", required=True,
                                      label_visibility="collapsed")
try:
    stats = api.stats(PERIODS[period])
except ApiError as exc:
    session.show_error(exc)
    st.stop()

pal = theme.colors()
totals, review, latency = stats["totals"], stats["review"], stats["latency"]


def ms(value: float | None) -> str:
    return DASH if value is None else f"{value:.0f} ms"


st.html(ui.strip([
    ("swap_vert", count(totals["requests"]), "requêtes de l'API", None),
    ("speed", ms(latency["p95_ms"]), "temps de réponse p95", None),
    ("error", count(totals["server_errors"]), f"erreurs du serveur ({percent(latency['error_rate'])})",
     "alert" if totals["server_errors"] else None),
    ("frame_inspect", count(totals["analyses"]), "analyses d'échographies", "accent" if totals["analyses"] else None),
    ("rule", percent(review["acceptance_rate"]), "mesures de l'IA validées sans correction", None),
    ("monitor_heart", count(totals["growth_alerts"]), "alertes de croissance",
     "alert" if totals["growth_alerts"] else None),
]))

st.subheader("Activité et temps de réponse")
activity, speed = st.columns(2, gap="large")
with activity:
    st.markdown("**Requêtes par jour**")
    st.plotly_chart(charts.activity_figure(stats, pal), theme="streamlit", config=charts.CONFIG, key="activite")
    st.caption(f"{count(totals['client_errors'])} requête(s) refusée(s) par l'API (4xx : session expirée, dossier "
               "introuvable, saisie invalide), comptées parmi les requêtes traitées.")
with speed:
    st.markdown("**Temps de réponse des routes les plus appelées**")
    if stats["routes"]:
        st.plotly_chart(charts.latency_figure(stats, pal), theme="streamlit", config=charts.CONFIG, key="latence")
        st.caption(f"Médiane de l'API sur la période : {ms(latency['p50_ms'])}. L'analyse d'image, plus longue, "
                   "est détaillée plus bas.")
    else:
        st.html(ui.empty("Aucune requête sur la période.", "hourglass_empty"))

st.subheader("Intelligence artificielle")
planes_col, review_col = st.columns(2, gap="large")
with planes_col:
    st.markdown("**Plans reconnus par le modèle M1**")
    if stats["planes"]:
        st.plotly_chart(charts.planes_figure(stats, pal), theme="streamlit", config=charts.CONFIG, key="plans")
        confidence = stats["analysis_ms"].get("mean_confidence")
        st.caption(f"Confiance moyenne du modèle de plans : {percent(confidence)}." if confidence is not None
                   else "Analyses faites sans classifieur de plans.")
    else:
        st.html(ui.empty("Aucune analyse sur la période : lancez-en une depuis « Analyser une échographie ».",
                         "frame_inspect"))
with review_col:
    st.markdown("**Décisions des médecins sur les mesures de l'IA**")
    if review["proposed"]:
        st.plotly_chart(charts.review_figure(stats, pal), theme="streamlit", config=charts.CONFIG, key="decisions")
        gaps = ", ".join(f"{MEASURE_LABELS.get(k, k)} {mm(v)}" for k, v in review["correction_mae_by_kind"].items())
        st.caption(f"Écart moyen entre l'IA et la valeur corrigée : {mm(review['correction_mae_mm'])}"
                   + (f" ({gaps})." if gaps else "."))
    else:
        st.html(ui.empty("Aucune mesure proposée par l'IA sur la période.", "rule"))

stages_col, models_col = st.columns(2, gap="large")
with stages_col:
    st.markdown("**Durée d'une analyse, étape par étape**")
    if stats["stages_ms"]:
        st.plotly_chart(charts.stages_figure(stats, pal), theme="streamlit", config=charts.CONFIG, key="etapes")
        st.caption(f"Analyse complète : {ms(stats['analysis_ms']['p50_ms'])} en médiane, "
                   f"{ms(stats['analysis_ms']['p95_ms'])} pour 95 % des analyses.")
    else:
        st.html(ui.empty("Pas encore de mesure du temps d'analyse.", "timer"))
with models_col:
    st.markdown("**Scores des modèles chargés**")
    scores = [s for s in stats["models"] if s["metric"] in METRICS]
    if scores:
        st.dataframe([{"Modèle": MODULE_NAMES.get(s["key"], s["key"]), "Mesure": METRICS[s["metric"]],
                       "Score": s["value"]} for s in scores], hide_index=True, width="stretch",
                     column_config={"Score": st.column_config.NumberColumn("Score", format="%.3f")})
        st.caption("Scores enregistrés à l'export ONNX, sur les images de validation ou de test (découpage par "
                   "patiente).")
    else:
        st.html(ui.empty("Aucun modèle chargé par l'API.", "model_training"))

automation = stats["automation"]
st.caption(f"Automatisation n8n sur la période : {count(automation.get('envoye', 0))} événement(s) envoyé(s), "
           f"{count(automation.get('echec', 0))} échec(s), {count(automation.get('desactive', 0))} non envoyé(s) "
           "(n8n non configuré).")

with st.expander("Données des graphiques", icon=":material/table:"):
    st.markdown("**Requêtes par jour**")
    st.dataframe([{"Jour": format_date(d["day"]), "Requêtes": d["count"], "Erreurs du serveur": d["errors"]}
                  for d in stats["requests_per_day"]], hide_index=True, width="stretch")
    if stats["routes"]:
        st.markdown("**Routes**")
        st.dataframe([{"Route": f"{r['method']} {r['route']}", "Appels": r["count"], "Erreurs": r["errors"],
                       "p50 (ms)": r["p50_ms"], "p95 (ms)": r["p95_ms"]} for r in stats["routes"]],
                     hide_index=True, width="stretch")
    if stats["planes"]:
        st.markdown("**Plans reconnus**")
        st.dataframe([{"Plan": plane_fr(s["label"]) if s["label"] != "Sans classifieur" else s["label"],
                       "Analyses": s["count"]} for s in stats["planes"]], hide_index=True, width="stretch")
