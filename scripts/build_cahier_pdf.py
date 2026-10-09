"""Exporte le cahier des charges Markdown en PDF (mise en page A4, figures incluses).

    pip install playwright && playwright install chromium     # une fois
    python scripts/build_cahier_pdf.py                         # docs/specifications/..._v2.pdf

Le Markdown (docs/specifications/Cahier_des_charges_FetoVision_v2.md) est la source : on le
modifie par pull request, puis on régénère le PDF avec ce script dans la même pull request.
markdown-it-py fait partie des dépendances verrouillées ; Playwright s'installe à part.
"""
from __future__ import annotations

import argparse
import base64
import re
import sys
from pathlib import Path

from markdown_it import MarkdownIt

ROOT = Path(__file__).resolve().parents[1]
SPEC = ROOT / "docs" / "specifications"
SOURCE = SPEC / "Cahier_des_charges_FetoVision_v2.md"

CSS = """
@page { size: A4; margin: 22mm 18mm 20mm 18mm; }
html { font-family: Inter, "DejaVu Sans", sans-serif; font-size: 9.6pt; color: #1b2a2f; line-height: 1.45; }
body { margin: 0; }
h1, h2, h3 { color: #0b4f4c; line-height: 1.2; break-after: avoid; }
h2 { font-size: 15pt; margin: 18pt 0 6pt; padding-bottom: 3pt; border-bottom: 1.5pt solid #0f6e6a; }
h3 { font-size: 11.5pt; margin: 12pt 0 4pt; }
p, li { text-align: justify; hyphens: auto; }
a { color: #0f6e6a; text-decoration: none; word-break: break-all; }
code { font-family: "DejaVu Sans Mono", monospace; font-size: 8.4pt; background: #eef3f2; padding: 0 2pt;
       border-radius: 2pt; }
table { width: 100%; border-collapse: collapse; margin: 6pt 0 10pt; font-size: 8.4pt; break-inside: auto; }
thead { display: table-header-group; }
tr { break-inside: avoid; }
th { background: #0f6e6a; color: #fff; text-align: left; font-weight: 600; }
th, td { border: 0.6pt solid #c9d4d1; padding: 3pt 5pt; vertical-align: top; }
tbody tr:nth-child(even) td { background: #f5f7f6; }
blockquote { margin: 8pt 0; padding: 6pt 10pt; background: #e3f1ee; border-left: 3pt solid #0f6e6a; }
blockquote p { margin: 0; }
img { display: block; width: 100%; margin: 8pt 0 2pt; break-inside: avoid; break-after: avoid; }
.caption { text-align: center; color: #5b6b70; font-size: 8.4pt; font-style: italic; margin-top: -2pt;
           break-before: avoid; }
ol li, ul li { margin: 1pt 0; }
.cover { height: 247mm; display: flex; flex-direction: column; justify-content: center; break-after: page; }
.cover h1 { font-size: 28pt; margin: 0 0 10pt; color: #071316; border: 0; }
.cover h1::before { content: "PROJET CAPSTONE"; display: block; font-size: 10pt; letter-spacing: 0.25em;
                    color: #0f6e6a; margin-bottom: 14pt; }
.cover p:first-of-type { font-size: 13pt; color: #0b4f4c; margin-bottom: 22pt; text-align: left; }
.cover p { text-align: left; }
.cover table { width: auto; margin-top: 26pt; font-size: 9.6pt; }
.cover table th { display: none; }
.cover table td { border: 0; padding: 3pt 14pt 3pt 0; background: none !important; }
.cover table td:first-child { color: #5b6b70; }
.front { break-after: page; }
.toc { break-after: page; }
.toc ol { columns: 1; font-size: 10.5pt; line-height: 1.9; }
"""

HEADER = ('<div style="font-size:7.5pt;width:100%;padding:0 18mm;color:#5b6b70;display:flex;'
          'justify-content:space-between;font-family:Inter,sans-serif">'
          '<span>Cahier des charges · FetoVision</span><span>EMSI Marrakech · Capstone 5IIR IA &amp; Data · '
          '2026–2027</span></div>')
FOOTER = ('<div style="font-size:7.5pt;width:100%;padding:0 18mm;color:#5b6b70;display:flex;'
          'justify-content:space-between;font-family:Inter,sans-serif">'
          '<span>Version {version}</span><span>Page <span class="pageNumber"></span> / '
          '<span class="totalPages"></span></span></div>')


def inline_figures(html: str, base: Path) -> str:
    """Images SVG/PNG relatives incluses dans le HTML (data URI) : PDF autonome."""
    def replace(match: re.Match) -> str:
        path = base / match.group(1)
        mime = "image/svg+xml" if path.suffix == ".svg" else "image/png"
        return f'src="data:{mime};base64,{base64.b64encode(path.read_bytes()).decode()}"'
    return re.sub(r'src="(figures/[^"]+)"', replace, html)


def to_html(markdown: str) -> str:
    body = MarkdownIt("commonmark").enable("table").render(markdown)
    body = re.sub(r"<p><em>(Figure [^<]*)</em></p>", r'<p class="caption">\1</p>', body)  # légendes
    body = re.sub(r"\b(ENF|EF|OS|UC)-(\d{2})\b", "\\1\u2011\\2", body)  # « ENF-01 » jamais coupé en fin de ligne
    first_h2 = body.index("<h2")
    toc_start = body.index("<h2>Sommaire</h2>")
    toc_end = body.index("<h2", toc_start + 5)
    body = (f'<section class="cover">{body[:first_h2]}</section>'
            f'<section class="front">{body[first_h2:toc_start]}</section>'
            f'<section class="toc">{body[toc_start:toc_end]}</section>' + body[toc_end:])
    return (f'<!doctype html><html lang="fr"><head><meta charset="utf-8"><title>Cahier des charges FetoVision'
            f'</title><style>{CSS}</style></head><body>{inline_figures(body, SPEC)}</body></html>')


def main() -> int:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--source", default=str(SOURCE))
    parser.add_argument("--html", help="enregistre aussi le HTML intermédiaire (contrôle de mise en page)")
    args = parser.parse_args()
    source = Path(args.source)
    markdown = source.read_text(encoding="utf-8")
    version = re.search(r"\*\*(\d+\.\d+) · ([^*]+?)\*\*", markdown)
    version_label = f"{version.group(1)} · {version.group(2)}" if version else ""
    html = to_html(markdown)
    if args.html:
        Path(args.html).write_text(html, encoding="utf-8")
    try:
        from playwright.sync_api import sync_playwright
    except ImportError:
        print("Playwright absent : pip install playwright && playwright install chromium")
        return 1
    target = source.with_suffix(".pdf")
    with sync_playwright() as p:
        browser = p.chromium.launch()
        page = browser.new_page()
        page.set_content(html, wait_until="load")
        page.pdf(path=str(target), format="A4", print_background=True, display_header_footer=True,
                 header_template=HEADER, footer_template=FOOTER.format(version=version_label),
                 margin={"top": "22mm", "bottom": "20mm", "left": "18mm", "right": "18mm"})
        browser.close()
    print(f"PDF écrit : {target.relative_to(ROOT)} ({target.stat().st_size // 1024} Ko)")
    return 0


if __name__ == "__main__":
    sys.exit(main())
