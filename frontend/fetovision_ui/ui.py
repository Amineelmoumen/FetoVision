"""Composants HTML de l'interface : lectures d'étrier, pastilles d'état, frise de la grossesse...

Chaque fonction renvoie du HTML (texte échappé) ; les couleurs viennent de static/style.css,
qui suit le thème affiché. Les écrans les affichent avec st.html.
"""
from __future__ import annotations

from datetime import date, timedelta
from html import escape

from .format import DASH, format_date, ga_label

STATUS = {  # état d'une mesure : (mot, ton, icône)
    "a_valider": ("À valider", "wait", "pending"),
    "validee": ("Validée", "ok", "check_circle"),
    "corrigee": ("Corrigée", "info", "edit"),
    "rejetee": ("Rejetée", "alert", "block"),
}
GROWTH = {  # interprétation du poids fœtal : (mot court, ton, icône)
    "sga_severe": ("PAG sévère, < p3", "alert", "warning"),
    "sga": ("PAG, < p10", "alert", "warning"),
    "lga": ("GAG, > p90", "alert", "warning"),
    "normal": ("Croissance p10 à p90", "ok", "check"),
}
WINDOW_STATUS = {
    "faite": ("Faite", "check_circle"),
    "en_cours": ("À faire maintenant", "radio_button_checked"),
    "a_venir": ("À venir", "event"),
    "manquee": ("Pas d'examen dans la fenêtre", "error"),
    "inconnue": ("DDR inconnue", "help"),
}
ROLES = {"admin": "Administrateur", "medecin": "Médecin", "automatisation": "Automatisation"}
SCALE_WEEKS = 42.0


def icon(name: str) -> str:
    return f'<span class="fv-icon" aria-hidden="true">{escape(name)}</span>'


def chip(label: str, tone: str | None = None, icon_name: str | None = None, title: str | None = None) -> str:
    css = f"fv-chip fv-chip--{tone}" if tone else "fv-chip"
    hint = f' title="{escape(title)}"' if title else ""
    return f'<span class="{css}"{hint}>{icon(icon_name) if icon_name else ""}{escape(label)}</span>'


def status_chip(status: str) -> str:
    label, tone, name = STATUS.get(status, (status, None, "help"))
    return chip(label, tone, name)


def growth_chip(growth: dict | None) -> str:
    """Pastille de croissance ; vide quand le percentile est inconnu (pas d'EPF ou pas de DDR)."""
    if not growth or growth.get("code") not in GROWTH:
        return ""
    label, tone, name = GROWTH[growth["code"]]
    return chip(label, tone, name, title=growth.get("label"))


def chips(*items: str) -> str:
    return f'<div class="fv-chips">{"".join(i for i in items if i)}</div>'


def readout(label: str, value: str, unit: str = "mm", meta: str | None = None, status: str | None = None,
            title: str | None = None, was: str | None = None, show_status: bool = False) -> str:
    """Lecture d'étrier : « + PC  284,5 mm » comme dans le cadre de mesures d'un échographe.

    `status` colore le trait de gauche ; `show_status` ajoute l'état en toutes lettres (pastille)."""
    attrs = f' data-status="{escape(status)}"' if status else ""
    attrs += f' title="{escape(title)}"' if title else ""
    unit_html = f"<small>{escape(unit)}</small>" if unit and value != DASH else ""
    meta_html = ""
    if was or meta:
        parts = []
        if was:
            parts.append(f'IA : <span class="fv-readout__was">{escape(was)}</span>')
        if meta:
            parts.append(escape(meta))
        meta_html = f'<span class="fv-readout__meta">{" · ".join(parts)}</span>'
    badge = status_chip(status) if show_status and status else ""
    return (f'<div class="fv-readout"{attrs}><span class="fv-readout__head"><span class="fv-readout__label">'
            f'{escape(label)}</span>{badge}</span>'
            f'<span class="fv-readout__value">{escape(value)}{unit_html}</span>{meta_html}</div>')


def readouts(items: list[str]) -> str:
    return f'<div class="fv-readouts">{"".join(items)}</div>'


def strip(items: list[tuple[str, str, str, str | None]]) -> str:
    """Barre d'état : (icône, nombre, libellé, ton) ; le ton colore seulement ce qui demande une action."""
    cells = []
    for name, count, label, tone in items:
        tone_attr = f' data-tone="{escape(tone)}"' if tone else ""
        cells.append(f'<div class="fv-strip__item"{tone_attr}>{icon(name)}'
                     f'<span class="fv-strip__count">{escape(str(count))}</span>'
                     f'<span class="fv-strip__label">{escape(label)}</span></div>')
    return f'<div class="fv-strip">{"".join(cells)}</div>'


def who(title: str, detail: str | None = None, large: bool = False) -> str:
    """Titre d'une ligne de liste (code patiente, examen...) et sa précision, texte échappé."""
    size = ' style="font-size:1.05rem"' if large else ""
    small = f"<small>{escape(detail)}</small>" if detail else ""
    return f'<div class="fv-row__who"{size}>{escape(title)}{small}</div>'


def hint(text: str, icons: list[tuple[str, str]]) -> str:
    """Ligne d'aide : « Pour chaque mesure : ✓ valider, ✎ corriger... »."""
    parts = "".join(f"{icon(name)}{escape(label)}" for name, label in icons)
    return f'<div class="fv-hint">{escape(text)}{parts}</div>'


def empty(message: str, icon_name: str = "info", positive: bool = False) -> str:
    """État vide : une phrase qui dit quoi faire ; `positive` (tout est traité) colore l'icône en vert."""
    css = "fv-empty fv-empty--ok" if positive else "fv-empty"
    return f'<div class="{css}">{icon(icon_name)}{escape(message)}</div>'


def initials(name: str) -> str:
    words = [w for w in name.replace("-", " ").replace(".", " ").split() if w[:1].isalpha()]
    words = [w for w in words if w.lower() not in {"dr", "pr"}] or words
    return "".join(w[0] for w in words[:2]).upper() or "?"


def identity(user: dict) -> str:
    name = user.get("full_name") or user.get("email", "")
    role = ROLES.get(user.get("role", ""), user.get("role", ""))
    detail = role if not user.get("full_name") or user.get("email") == "poste-local" else f"{role} · {user['email']}"
    if user.get("email") == "poste-local":
        detail = f"{role}, sans connexion"
    return (f'<div class="fv-id"><span class="fv-id__mark" aria-hidden="true">{escape(initials(name))}</span>'
            f'<span class="fv-id__name">{escape(name)}</span><span class="fv-id__role">{escape(detail)}</span></div>')


def status_line(text: str, online: bool = True) -> str:
    css = "fv-status" if online else "fv-status fv-status--off"
    dot = '<span class="fv-status__dot" aria-hidden="true"></span>'
    return f'<div class="{css}">{dot}<span>{escape(text)}</span></div>'


def disclaimer(text: str) -> str:
    return f'<div class="fv-disclaimer">{escape(text)}</div>'


def _pos(weeks: float) -> str:
    return f"{max(0.0, min(weeks, SCALE_WEEKS)) / SCALE_WEEKS * 100:.2f}%"


def _span(start: float, end: float, gap: float = 0.0) -> str:
    left = max(0.0, min(start, SCALE_WEEKS))
    right = max(left, min(end, SCALE_WEEKS))
    return f"left:{_pos(left)};width:{max(0.0, (right - left) / SCALE_WEEKS * 100 - gap):.2f}%"


def _window_dates(lmp: date | None, start: float, end: float) -> str:
    if lmp is None:
        return ""
    first, last = lmp + timedelta(weeks=start), lmp + timedelta(weeks=end) - timedelta(days=1)
    return f"du {format_date(first)} au {format_date(last)}"


def timeline(data: dict) -> str:
    """Frise de la grossesse : trimestres, échographies recommandées, examens, aujourd'hui."""
    lmp = date.fromisoformat(data["lmp_date"]) if data.get("lmp_date") else None
    today = data.get("ga_today_weeks")
    track = []
    for tri in data["trimesters"]:
        track.append(f'<div class="fv-track__tri" style="{_span(tri["start_weeks"], tri["end_weeks"], 0.5)}">'
                     f'<span>{escape(tri["label"])}</span></div>')
    if today is not None:
        track.append(f'<div class="fv-track__elapsed" style="{_span(0, today)}"></div>')
    for window in data["windows"]:
        label, _ = WINDOW_STATUS.get(window["status"], (window["status"], ""))
        track.append(f'<div class="fv-track__window" data-status="{escape(window["status"])}" '
                     f'style="{_span(window["start_weeks"], window["end_weeks"])}" '
                     f'title="{escape(window["label"])} : {escape(label)}"></div>')
    for exam in data["exams"]:
        if exam.get("ga_weeks") is None:
            continue
        hint = f"Examen du {format_date(exam['exam_date'])} ({ga_label(exam['ga_weeks'])})"
        track.append(f'<div class="fv-track__exam" data-alert="{str(bool(exam.get("alert"))).lower()}" '
                     f'data-provisional="{str(bool(exam.get("provisional"))).lower()}" '
                     f'style="left:{_pos(exam["ga_weeks"])}" title="{escape(hint)}"></div>')
    if today is not None:
        track.append(f'<div class="fv-track__today" style="left:{_pos(today)}" title="Aujourd\'hui"></div>')
    scale = "".join(f'<span style="left:{_pos(w)}">{w}{" SA" if w == 0 else ""}</span>' for w in range(0, 41, 5))
    now = (f"Aujourd'hui <b>{escape(ga_label(today))}</b>" if today is not None
           else "Renseignez la DDR pour situer la grossesse et ses échographies")
    windows = []
    for window in data["windows"]:
        label, name = WINDOW_STATUS.get(window["status"], (window["status"], "help"))
        when = _window_dates(lmp, window["start_weeks"], window["end_weeks"])
        weeks = f"{window['start_weeks']:.0f} à {window['end_weeks'] - 1:.0f} SA + 6 j"
        windows.append(f'<div class="fv-window" data-status="{escape(window["status"])}">{icon(name)}'
                       f'<span><b>{escape(window["label"])}</b><small>{escape(weeks)}'
                       f'{(", " + escape(when)) if when else ""}</small><small>{escape(label)}</small></span></div>')
    return (f'<div class="fv-timeline"><div class="fv-timeline__head"><span class="fv-timeline__title">'
            f'Grossesse et échographies recommandées</span><span class="fv-timeline__now">{now}</span></div>'
            f'<div class="fv-track">{"".join(track)}<div class="fv-track__scale">{scale}</div></div>'
            f'<div class="fv-windows">{"".join(windows)}</div></div>')


def hud(items: list[tuple[str, str]], live: str | None = None) -> str:
    """Ligne d'information au-dessus de l'image, comme l'en-tête de l'écran d'un échographe."""
    parts = [f'<span class="fv-hud__live">{escape(live)}</span>'] if live else []
    parts += [f"<span>{escape(k)} <b>{escape(v)}</b></span>" for k, v in items]
    return f'<div class="fv-hud">{"".join(parts)}</div>'


def legend(items: list[dict]) -> str:
    chips_html = "".join(f'<span class="fv-chip"><span class="fv-dot" style="background:{escape(i["color"])}"></span>'
                         f'{escape(i["label"])}</span>' for i in items)
    return f'<div class="fv-legend">{chips_html}</div>'


STATIC = "app/static"  # fichiers de frontend/static servis par Streamlit (server.enableStaticServing)


def scan(readout_text: str = "PC 284,5 mm", *, moving: bool = True) -> str:
    """Secteur d'échographie dessiné (static/fan.svg) avec son cadre de mesure, comme sur l'appareil.

    st.html retire le SVG en ligne (assainissement « html ») : le dessin est une image, le cadre de
    mesure reste du HTML pour garder la police des lectures."""
    picture = "fan.svg" if moving else "fan_still.svg"
    return (f'<div class="fv-scan"><img src="{STATIC}/{picture}" alt="" draggable="false">'
            f'<span class="fv-scan__readout"><b>+</b> {escape(readout_text)}</span></div>')


def hero(title: str, points: list[str]) -> str:
    """Panneau de la page de connexion : marque, secteur d'échographie animé, promesse en trois lignes."""
    items = "".join(f"<li>{escape(p)}</li>" for p in points)
    return (f'<div class="fv-hero"><div class="fv-hero__brand"><img src="{STATIC}/logo_icon.svg" alt="">FetoVision'
            f'</div>{scan()}<div class="fv-hero__copy"><h2>{escape(title)}</h2><ul>{items}</ul></div></div>')


def screen_placeholder(message: str) -> str:
    return f'<div class="fv-screen-empty"><div>{scan("PC — mm", moving=False)}<p>{escape(message)}</p></div></div>'


def flow(nodes: list[tuple[str, str, str]]) -> str:
    """Schéma d'un workflow n8n : (titre, détail, type) reliés par des flèches."""
    parts = []
    for i, (title, detail, kind) in enumerate(nodes):
        if i:
            parts.append('<span class="fv-flow__arrow" aria-hidden="true">arrow_forward</span>')
        parts.append(f'<div class="fv-flow__node" data-kind="{escape(kind)}"><b>{escape(title)}</b>'
                     f'<small>{escape(detail)}</small></div>')
    return f'<div class="fv-flow">{"".join(parts)}</div>'


def lede(text: str) -> str:
    return f'<p class="fv-lede">{escape(text)}</p>'


def value_or_dash(value, fmt) -> str:
    return DASH if value is None else fmt(value)
