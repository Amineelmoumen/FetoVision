# Cahier des charges

| Fichier | Rôle |
|---|---|
| `Cahier_des_charges_FetoVision_v2.md` | **Version en vigueur (2.1)**, source à modifier par pull request |
| `Cahier_des_charges_FetoVision_v2.pdf` | Export PDF de la version 2.1 (à remettre à l'encadrant) |
| `figures/` | Figures de la version 2.1 (PNG), communes au Markdown et au PDF |
| `Cahier_des_charges_FetoVision.pdf` | Version 1.0 du 7 octobre 2026, conservée sans modification |

L'annexe A de la version 2.1 liste les changements par rapport à la version 2.0. La version 2.0
et son annexe des corrections de la version 1.0 restent consultables dans l'historique Git.

Après une modification du Markdown, régénérer le PDF dans la même pull request :

```bash
pip install playwright && playwright install chromium    # une fois
python scripts/build_cahier_pdf.py
```
