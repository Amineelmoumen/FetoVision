"""Automatisations (TP4, administrateurs) : ce que l'API envoie à n8n, et ce que n8n en fait."""
from __future__ import annotations

import os
from pathlib import Path

import streamlit as st

from fetovision_ui import session, ui
from fetovision_ui.api import ApiError
from fetovision_ui.format import DELIVERY_LABELS, EVENT_LABELS, count, format_datetime

WORKFLOWS = {
    "fetovision_alertes.json": "Alertes de croissance et journal",
    "fetovision_rapport_hebdo.json": "Rapport hebdomadaire",
}


def automation_dir() -> Path:
    default = Path(__file__).resolve().parents[2] / "automation" / "n8n"
    return Path(os.environ.get("FETOVISION_AUTOMATION_DIR", default))


api = session.client()
st.title("Automatisations")
st.caption("À chaque nouvel examen, et quand un poids fœtal sort de p10 à p90, l'API prévient le workflow n8n : "
           "journal dans Google Sheets, e-mail d'alerte au médecin. Code pseudonyme uniquement.")
session.show_flash()
if not session.is_admin():
    st.warning("Écran réservé aux administrateurs.", icon=":material/lock:")
    st.stop()

try:
    status = api.automation_status()
    events = api.automation_events(limit=100)
except ApiError as exc:
    session.show_error(exc)
    st.stop()

counts = status["counts"]
st.html(ui.strip([
    ("conversion_path", "Activé" if status["enabled"] else "Désactivé",
     f"webhook n8n ({status['target']})" if status["enabled"] else "N8N_WEBHOOK_URL non configurée",
     "accent" if status["enabled"] else "wait"),
    ("key", "Oui" if status["secret"] else "Non", "secret partagé (N8N_SECRET)", None if status["secret"] else "wait"),
    ("send", count(counts.get("envoye", 0)), "événements envoyés", None),
    ("error", count(counts.get("echec", 0)), "échecs d'envoi", "alert" if counts.get("echec") else None),
]))

flows, test = st.columns([3, 2], gap="large")
with flows:
    st.subheader("Les deux workflows")
    st.markdown("**Alertes de croissance et journal** (déclenché par l'API)")
    st.html(ui.flow([("Webhook", "POST /webhook/fetovision, secret vérifié", "trigger"),
                     ("IF", "alerte de croissance ?", "logic"),
                     ("E-mail", "au médecin, lien vers le dossier", "alert"),
                     ("Google Sheets", "une ligne par événement", "store")]))
    st.markdown("**Rapport hebdomadaire** (chaque lundi à 8 h)")
    st.html(ui.flow([("Planification", "lundi, 8 h", "trigger"),
                     ("HTTP Request", "GET /api/stats?days=7", "logic"),
                     ("Code", "mise en forme du rapport", "logic"),
                     ("E-mail", "à l'équipe", "alert")]))
    folder = automation_dir()
    available = [(name, label) for name, label in WORKFLOWS.items() if (folder / name).is_file()]
    if available:
        with st.container(horizontal=True, gap="small"):
            for name, label in available:
                st.download_button(label, data=(folder / name).read_bytes(), file_name=name,
                                   mime="application/json", icon=":material/download:", key=f"wf_{name}")
    st.caption("Import dans n8n : Workflows, Import from File, puis identifiants SMTP, Google Sheets et Header Auth "
               "(mode d'emploi : automation/n8n/README.md).")
with test:
    st.subheader("Tester la liaison")
    st.caption("Envoie tout de suite un événement « test » au webhook et affiche la réponse de n8n.")
    if st.button("Envoyer un événement de test", type="primary", icon=":material/send:", width="stretch"):
        try:
            sent = api.automation_test()
        except ApiError as exc:
            session.show_error(exc)
        else:
            label = DELIVERY_LABELS.get(sent["status"], sent["status"])
            if sent["status"] == "envoye":
                session.flash(f"Test envoyé : n8n a répondu {sent['http_status']}.")
            else:
                session.flash(f"Test {label.lower()} : {sent['detail'] or 'sans réponse de n8n'}", kind="warning")
            st.rerun()
    last = status.get("last")
    if last:
        st.caption(f"Dernier événement : {EVENT_LABELS.get(last['event'], last['event'])}, "
                   f"{DELIVERY_LABELS.get(last['status'], last['status']).lower()} "
                   f"le {format_datetime(last['at'], st.context.timezone_offset)}.")

st.subheader("Derniers événements")
if not events:
    st.html(ui.empty("Aucun événement pour l'instant : enregistrez un examen ou envoyez un test.", "inbox"))
else:
    offset = st.context.timezone_offset
    st.dataframe([{"Date": format_datetime(e["at"], offset), "Événement": EVENT_LABELS.get(e["event"], e["event"]),
                   "Patiente": e["patient_code"] or "", "Envoi": DELIVERY_LABELS.get(e["status"], e["status"]),
                   "Réponse de n8n": str(e["http_status"]) if e["http_status"] else "—", "Détail": e["detail"]}
                  for e in events],
                 hide_index=True, width="stretch",
                 column_config={"Détail": st.column_config.TextColumn("Détail", width="large")})
