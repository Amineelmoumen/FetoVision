"""Compte rendu PDF d'un examen (ReportLab : pur Python, s'installe partout)."""
from __future__ import annotations

import io
from datetime import datetime
from xml.sax.saxutils import escape

from reportlab.lib import colors
from reportlab.lib.pagesizes import A4
from reportlab.lib.styles import ParagraphStyle, getSampleStyleSheet
from reportlab.lib.units import cm
from reportlab.platypus import Paragraph, SimpleDocTemplate, Spacer, Table, TableStyle

LABELS = {"hc": "Périmètre céphalique (PC)", "bpd": "Diamètre bipariétal (BIP)",
          "ofd": "Diamètre fronto-occipital (DFO)", "ac": "Périmètre abdominal (PA)",
          "fl": "Longueur fémorale (LF)"}
TEAL = colors.HexColor("#0f766e")
STATUS = {"a_valider": "IA, à valider", "validee": "Validée", "corrigee": "Corrigée", "rejetee": "Rejetée"}


def _status(m) -> str:
    """Source et décision du médecin : « IA, validée », « Corrigée (IA : 182,0 mm) », « Manuelle »."""
    if m.source != "ia":
        return "Manuelle"
    if m.status == "corrigee" and m.ai_value_mm is not None:
        return f"Corrigée (IA : {m.ai_value_mm:.1f} mm)".replace(".", ",")
    return "IA, validée" if m.status == "validee" else STATUS.get(m.status, m.status)


def _table(rows: list[list[str]], widths: list[float]) -> Table:
    t = Table(rows, colWidths=widths)
    t.setStyle(TableStyle([
        ("BACKGROUND", (0, 0), (-1, 0), TEAL),
        ("TEXTCOLOR", (0, 0), (-1, 0), colors.white),
        ("FONTNAME", (0, 0), (-1, 0), "Helvetica-Bold"),
        ("FONTSIZE", (0, 0), (-1, -1), 10),
        ("GRID", (0, 0), (-1, -1), 0.4, colors.HexColor("#cbd5e1")),
        ("ROWBACKGROUNDS", (0, 1), (-1, -1), [colors.white, colors.HexColor("#f1f5f9")]),
        ("VALIGN", (0, 0), (-1, -1), "MIDDLE"),
        ("TOPPADDING", (0, 0), (-1, -1), 5),
        ("BOTTOMPADDING", (0, 0), (-1, -1), 5),
    ]))
    return t


def exam_report_pdf(patient, exam, assessment: dict) -> bytes:
    buf = io.BytesIO()
    doc = SimpleDocTemplate(buf, pagesize=A4, leftMargin=2 * cm, rightMargin=2 * cm, topMargin=1.8 * cm,
                            bottomMargin=1.8 * cm, title=f"FetoVision - examen {exam.id}",
                            author="FetoVision")
    styles = getSampleStyleSheet()
    h1 = ParagraphStyle("h1", parent=styles["Title"], textColor=TEAL, fontSize=18, spaceAfter=4)
    h2 = ParagraphStyle("h2", parent=styles["Heading2"], textColor=TEAL, spaceBefore=10)
    small = ParagraphStyle("small", parent=styles["Normal"], fontSize=8, textColor=colors.HexColor("#475569"))

    story = [
        Paragraph("FetoVision — Compte rendu biométrique", h1),
        Paragraph(f"Patiente : <b>{escape(patient.code)}</b> &nbsp;&nbsp; Examen n° {exam.id} du "
                  f"{exam.exam_date:%d/%m/%Y}", styles["Normal"]),
        Paragraph(f"DDR : {patient.lmp_date:%d/%m/%Y}" if patient.lmp_date else "DDR : non renseignée",
                  styles["Normal"]),
        Spacer(1, 8),
        Paragraph("Mesures", h2),
    ]
    rows = [["Mesure", "Valeur", "Source et validation"]]
    kept = [m for m in exam.measurements if m.status != "rejetee"]
    for m in sorted(kept, key=lambda m: list(LABELS).index(m.kind)):
        rows.append([LABELS.get(m.kind, m.kind), f"{m.value_mm:.1f} mm".replace(".", ","), _status(m)])
    if len(rows) == 1:
        rows.append(["Aucune mesure", "—", "—"])
    story.append(_table(rows, [7.5 * cm, 3.5 * cm, 6 * cm]))
    rejected = len(exam.measurements) - len(kept)
    pending = sum(m.status == "a_valider" for m in kept)
    if rejected:
        story.append(Paragraph(f"{rejected} mesure(s) proposée(s) par l'IA rejetée(s) par le médecin : exclue(s) "
                               "du calcul.", small))
    if pending:
        story.append(Paragraph(f"<b>Synthèse provisoire</b> : {pending} mesure(s) de l'IA restent à valider.",
                               styles["Normal"]))

    def fmt(value, pattern):
        return pattern.format(value) if value is not None else "—"

    story += [Paragraph("Synthèse", h2), _table([
        ["Indicateur", "Valeur"],
        ["Âge gestationnel de référence (DDR)", assessment.get("ga_reference_label") or "—"],
        ["Âge gestationnel biométrique (Hadlock)", assessment.get("ga_biometry_label") or "—"],
        ["Poids fœtal estimé", fmt(assessment.get("efw_g"), "{:.0f} g")],
        ["Formule", assessment.get("efw_formula") or "—"],
        ["Percentile du poids (Hadlock 1991)", fmt(assessment.get("efw_percentile"), "{:.0f}e percentile")],
        ["Interprétation indicative", assessment.get("growth", {}).get("label", "—")],
    ], [8.5 * cm, 8.5 * cm])]
    if exam.notes:
        story += [Paragraph("Notes", h2), Paragraph(escape(exam.notes), styles["Normal"])]
    story += [Spacer(1, 18), Paragraph(
        "Document généré par FetoVision, projet académique (EMSI). Outil d'aide à la décision : "
        "les mesures automatiques et leur interprétation doivent être vérifiées et validées par un "
        f"médecin. Généré le {datetime.now():%d/%m/%Y à %H:%M}.", small)]
    doc.build(story)
    return buf.getvalue()
