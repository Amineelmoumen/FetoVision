"""Thèmes sombre (par défaut) et clair : feuille de style, choix du thème, couleurs des graphiques.

Streamlit applique lui-même les deux thèmes de .streamlit/config.toml aux composants natifs
et suit le réglage du système à la première visite. Le petit script ci-dessous :
- impose le thème sombre à la première visite (choix de l'équipe), puis respecte le choix
  de chaque praticien, mémorisé par le navigateur ;
- pose html[data-fv-theme="dark" | "light"] : nos composants HTML (lectures d'étrier, frise,
  cartes) en tirent leurs couleurs, définies dans static/style.css ;
- relance le script Python après un changement de thème, pour redessiner les graphiques
  Plotly avec les couleurs vérifiées pour ce fond.
"""
from __future__ import annotations

from pathlib import Path

import streamlit as st

STATIC = Path(__file__).resolve().parents[1] / "static"
RERUN_KEY = "fv_theme_rerun"

# Couleurs des graphiques par thème (vérifiées : écart en vision normale et daltonienne,
# contraste >= 3:1 sur le fond de l'application). Ordre fixe : sarcelle, corail, bleu,
# magenta, violet, or.
PALETTES = {
    "dark": {
        "series": ["#1fb0a8", "#f0705c", "#4a95ee", "#e2639d", "#9887ef", "#c38d14"],
        "accent": "#3fd3d0", "patient": "#ff7a6b", "ink": "#e3eef0", "muted": "#8fa9ae",
        "grid": "rgba(143, 169, 174, 0.16)", "band_outer": "rgba(63, 211, 208, 0.09)",
        "band_inner": "rgba(63, 211, 208, 0.17)", "median": "#3fd3d0",
        "ok": "#4cc38a", "wait": "#f2b84b", "alert": "#ff6b6b", "info": "#8fb3ff", "neutral": "#5d7479",
    },
    "light": {
        "series": ["#008f88", "#e0533f", "#257de0", "#d9488b", "#6a4ce2", "#b98000"],
        "accent": "#0b7a75", "patient": "#d9503f", "ink": "#12262b", "muted": "#5b7176",
        "grid": "rgba(18, 38, 43, 0.09)", "band_outer": "rgba(11, 122, 117, 0.08)",
        "band_inner": "rgba(11, 122, 117, 0.16)", "median": "#0b7a75",
        "ok": "#18794e", "wait": "#b07400", "alert": "#c5302c", "info": "#3b5bcc", "neutral": "#9aaeb2",
    },
}

BOOT = """
<div class="fv-theme" role="group" aria-label="Thème de l'interface">
  <button type="button" class="fv-theme__opt" data-fv-set="Dark" title="Salle d'échographie">
    <span class="fv-icon" aria-hidden="true">dark_mode</span>Sombre</button>
  <button type="button" class="fv-theme__opt" data-fv-set="Light" title="Papier clinique">
    <span class="fv-icon" aria-hidden="true">light_mode</span>Clair</button>
</div>
<script>
(() => {
  const w = window, doc = document, KEY = "fetovision-theme";
  const read = (k) => { try { return JSON.parse(w.localStorage.getItem(k)); } catch (e) { return null; } };
  const write = (k, v) => {
    try { w.localStorage.setItem(k, JSON.stringify(v)); } catch (e) { /* navigation privée */ }
  };
  const isDark = () => {
    const app = doc.querySelector(".stApp");
    const rgb = app ? getComputedStyle(app).backgroundColor.match(/\\d+/g) : null;
    if (!rgb) return true;
    const [r, g, b] = rgb.map(Number);
    return 0.299 * r + 0.587 * g + 0.114 * b < 128;
  };
  const actual = () => (isDark() ? "Dark" : "Light");
  const mark = () => {
    doc.documentElement.dataset.fvTheme = isDark() ? "dark" : "light";
    // thème changé dans le menu ⋮ de Streamlit : il devient le choix mémorisé
    if (w.__fvReady && !w.__fvApplying && read(KEY) !== actual()) write(KEY, actual());
  };
  const sleep = (ms) => new Promise((done) => setTimeout(done, ms));
  const rerun = () => {
    const button = doc.querySelector(".st-key-__RERUN__ button");
    if (button) button.click();
  };
  // Le thème natif de Streamlit se change par son menu (⋮) : on l'actionne sans l'afficher.
  async function apply(label) {
    const menu = '[data-testid="stMainMenu"]';
    const opener = doc.querySelector(`${menu} button`) || doc.querySelector(menu);
    if (!opener) return false;
    w.__fvApplying = true;
    doc.documentElement.classList.add("fv-switching");
    try {
      opener.click();
      let item = null;
      for (let i = 0; i < 40 && !item; i++) {
        await sleep(25);
        item = doc.querySelector(`[data-testid="stMainMenuItem-theme-${label}"]`);
      }
      if (item) item.click();
      await sleep(40);
      if (doc.querySelector('[data-testid^="stMainMenuItem-theme"]')) {
        doc.dispatchEvent(new KeyboardEvent("keydown", { key: "Escape", bubbles: true }));
      }
      write(KEY, label);
      return Boolean(item);
    } finally {
      setTimeout(() => {
        doc.documentElement.classList.remove("fv-switching");
        if (doc.activeElement && doc.activeElement.blur) doc.activeElement.blur();
        w.__fvApplying = false;
        mark();
        rerun();
      }, 120);
    }
  }
  w.fvSetTheme = apply;
  mark();
  if (!w.__fvThemeObserver) {
    w.__fvThemeObserver = new MutationObserver(mark);
    w.__fvThemeObserver.observe(doc.head, { childList: true, subtree: true, characterData: true });
    doc.addEventListener("click", (event) => {
      const option = event.target.closest("[data-fv-set]");
      if (option) apply(option.dataset.fvSet);
    });
  }
  // Au chargement : le choix mémorisé s'applique sur toutes les pages (Streamlit, lui, le retient
  // page par page) ; première visite : sombre, sauf si le praticien a déjà choisi dans le menu ⋮.
  if (!w.__fvThemeBooted) {
    w.__fvThemeBooted = true;
    let pref = read(KEY);
    if (pref !== "Dark" && pref !== "Light") {
      const chosen = read(`stActiveTheme-${w.location.pathname}-v2`);
      pref = chosen === "Light" || chosen === "Dark" ? chosen : "Dark";
      write(KEY, pref);
    }
    if (actual() !== pref) {
      setTimeout(() => apply(pref).finally(() => { w.__fvReady = true; }), 250);
    } else {
      w.__fvReady = true;
    }
  }
})();
</script>
""".replace("__RERUN__", RERUN_KEY)


def mode() -> str:
    """Thème affiché : « dark » ou « light » (sombre si Streamlit ne le sait pas encore)."""
    try:
        return "light" if st.context.theme.type == "light" else "dark"
    except Exception:  # noqa: BLE001  (tests AppTest : pas de navigateur)
        return "dark"


def colors() -> dict:
    return PALETTES[mode()]


def inject() -> None:
    """Feuille de style de l'application (à appeler à chaque exécution du script)."""
    st.html(STATIC / "style.css")


def theme_switch() -> None:
    """Sélecteur Sombre/Clair et script du thème, dans la barre latérale."""
    st.html(BOOT, unsafe_allow_javascript=True)
    # bouton invisible : le script le « clique » après un changement de thème pour redessiner les graphiques
    st.button("Redessiner", key=RERUN_KEY)
