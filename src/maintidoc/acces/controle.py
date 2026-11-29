"""Règles de contrôle d'accès documentaire par groupe (§2.4 du livrable 2).

Le principe : un élément indexé porte la liste ``groupes`` reprise de ``inventaire.csv`` (colonne
``groupe_acces``). Un utilisateur n'y accède que si l'intersection avec ses propres groupes est non
vide. Ce test est appliqué :
  1. AVANT la recherche, comme filtre de charge utile Qdrant (``filtre_groupes``) ;
  2. à l'ouverture d'une page, d'un document ou d'une image (``can_access_groups``).
"""

from __future__ import annotations

from ..schemas import User

# --------------------------------------------------------------------------------------
# Contrôle d'accès
# --------------------------------------------------------------------------------------

EQUIPMENT_GROUPS: dict[str, str] = {
    "ASTRAL": "techniciens_ventilation",
    "TRILOGY": "techniciens_ventilation",
    "LUISA": "techniciens_ventilation",
    "VENTILATION": "techniciens_ventilation",
    "ONDINE": "techniciens_ventilation",
    "RADICAL7": "techniciens_monitoring",
    "SENTEC": "techniciens_monitoring",
    "CAPNOSTAT5": "techniciens_monitoring",
    "COUGHASSIST": "techniciens_monitoring",
}


def equipment_group(equipment_id: str) -> str | None:
    prefix = equipment_id.upper().split("-", 1)[0]
    return EQUIPMENT_GROUPS.get(prefix)


def can_access_groups(user: User, document_groups: list[str]) -> bool:
    return bool(set(user.groups) & set(document_groups))


def can_access_equipment(user: User, equipment_id: str) -> bool:
    if "responsables" in user.groups:
        return True
    group = equipment_group(equipment_id)
    return group is not None and group in user.groups



def filtre_groupes(user: User):
    """Filtre Qdrant appliqué DANS la requête vectorielle : les points hors groupes ne sont jamais lus."""
    from qdrant_client import models

    if not user.groups:
        raise PermissionError(f"L'utilisateur {user.username} n'appartient à aucun groupe.")
    return models.Filter(must=[models.FieldCondition(key="groupes", match=models.MatchAny(any=list(user.groups)))])
