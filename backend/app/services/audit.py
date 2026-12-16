"""Journal d'audit (traçabilité) : chaque écriture importante y laisse une ligne.

La ligne est ajoutée dans la même transaction que la modification : pas d'action
sans trace, pas de trace d'une action annulée.
"""
from __future__ import annotations

from sqlalchemy.orm import Session

from ..models import AuditEvent

ACTIONS = {
    "compte.inscription": "Inscription",
    "compte.connexion": "Connexion",
    "compte.connexion_refusee": "Connexion refusée",
    "compte.modification": "Compte modifié",
    "patiente.creation": "Dossier créé",
    "patiente.modification": "Dossier modifié",
    "patiente.suppression": "Dossier supprimé",
    "examen.creation": "Examen créé",
    "examen.modification": "Examen modifié",
    "examen.suppression": "Examen supprimé",
    "mesure.ajout": "Mesure ajoutée",
    "mesure.validation": "Mesure de l'IA validée",
    "mesure.correction": "Mesure corrigée",
    "mesure.rejet": "Mesure rejetée",
    "mesure.suppression": "Mesure supprimée",
    "modeles.rechargement": "Modèles rechargés",
    "automatisation.test": "Test de l'automatisation",
}


def record(db: Session, actor: str, action: str, entity: str, entity_id: int | None = None, detail: str = "") -> None:
    """Ajoute l'événement à la session ; il est enregistré au prochain commit."""
    db.add(AuditEvent(actor=actor, action=action, entity=entity, entity_id=entity_id, detail=detail[:500]))
