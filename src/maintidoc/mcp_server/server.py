"""Serveur MCP du service de maintenance de démonstration (§6).

Outils exposés :
  get_equipment_history(equipment_id, user_token)
  get_open_tickets(equipment_id, user_token)
  create_ticket(equipment_id, title, description, approval_token, user_token, priority)

Le serveur contrôle les autorisations à CHAQUE appel à partir du jeton utilisateur signé
(``user_token`` est un paramètre technique ajouté aux signatures du sujet pour que le
serveur ne fasse jamais confiance à l'appelant). ``create_ticket`` exige un jeton
d'approbation lié à l'utilisateur et au contenu exact ; un même contenu ne crée qu'un ticket.

Lancement autonome : ``python -m maintidoc.mcp_server`` (HTTP streamable, port 8765).
"""

from __future__ import annotations

from functools import lru_cache
from typing import Any

from mcp.server.mcpserver import MCPServer
from mcp.server.mcpserver.exceptions import ToolError as MCPToolError

from ..config import get_settings
from ..equipment import EQUIPMENTS
from ..schemas import TicketDraft, User
from ..security import (
    can_access_equipment,
    idempotency_key,
    sanitize_untrusted,
    user_from_token,
    verify_approval_token,
)
from .store import MaintenanceStore


class ToolError(MCPToolError):
    """Refus explicite renvoyé au client MCP (message transmis, pas journalisé comme un crash)."""


@lru_cache
def get_store() -> MaintenanceStore:
    return MaintenanceStore(get_settings().maintenance_db)


def _authorize(user_token: str, equipment_id: str, tool: str) -> User:
    store = get_store()
    user = user_from_token(user_token)
    if user is None:
        store.audit("anonyme", tool, equipment_id, "refus: jeton invalide")
        raise ToolError("Authentification refusée : jeton utilisateur invalide ou expiré.")
    if equipment_id not in EQUIPMENTS or not store.equipment_exists(equipment_id):
        store.audit(user.username, tool, equipment_id, "refus: équipement inconnu")
        raise ToolError(f"Équipement inconnu : {equipment_id}")
    if not can_access_equipment(user, equipment_id):
        store.audit(user.username, tool, equipment_id, "refus: hors périmètre")
        raise ToolError(f"Accès refusé : {user.username} n'est pas habilité pour {equipment_id}.")
    return user


def _clean_rows(rows: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """Les champs libres des tickets sont aussi des données non fiables pour le modèle."""
    out = []
    for row in rows:
        row = dict(row)
        for field in ("title", "description"):
            row[field], _ = sanitize_untrusted(row.get(field) or "")
        out.append(row)
    return out


def get_equipment_history(equipment_id: str, user_token: str) -> dict[str, Any]:
    """Historique des interventions d'un équipement (20 dernières)."""
    user = _authorize(user_token, equipment_id, "get_equipment_history")
    rows = _clean_rows(get_store().history(equipment_id))
    get_store().audit(user.username, "get_equipment_history", equipment_id, f"ok ({len(rows)})")
    return {"equipment_id": equipment_id, "interventions": rows}


def get_open_tickets(equipment_id: str, user_token: str) -> dict[str, Any]:
    """Tickets encore ouverts pour un équipement."""
    user = _authorize(user_token, equipment_id, "get_open_tickets")
    rows = _clean_rows(get_store().open_tickets(equipment_id))
    get_store().audit(user.username, "get_open_tickets", equipment_id, f"ok ({len(rows)})")
    return {"equipment_id": equipment_id, "open_tickets": rows}


def create_ticket(equipment_id: str, title: str, description: str, approval_token: str, user_token: str,
                  priority: str = "normale") -> dict[str, Any]:
    """Crée un ticket UNIQUEMENT avec un jeton d'approbation valide pour ce contenu exact."""
    user = _authorize(user_token, equipment_id, "create_ticket")
    store = get_store()
    draft = TicketDraft(equipment_id=equipment_id, title=title, description=description, priority=priority)
    approval = verify_approval_token(approval_token, user.username, draft)
    if approval is None:
        store.audit(user.username, "create_ticket", equipment_id, "refus: approbation invalide")
        raise ToolError("Création refusée : approbation absente, expirée ou ne correspondant pas au contenu exact.")
    key = idempotency_key(user.username, draft)
    existing = store.by_idempotency_key(key)
    if existing:
        store.audit(user.username, "create_ticket", equipment_id, f"doublon évité ({existing['ticket_id']})")
        return {**existing, "duplicate": True}
    if store.nonce_used(approval["nonce"]):
        store.audit(user.username, "create_ticket", equipment_id, "refus: approbation déjà utilisée")
        raise ToolError("Création refusée : ce jeton d'approbation a déjà été utilisé.")
    ticket = store.create_ticket(equipment_id, title, description, priority, user.username, key, approval["nonce"])
    store.audit(user.username, "create_ticket", equipment_id, f"créé ({ticket['ticket_id']})")
    return ticket


def build_server() -> MCPServer:
    server = MCPServer(name="maintidoc-maintenance",
                       instructions="Service de maintenance de démonstration (données fictives).")
    for tool in (get_equipment_history, get_open_tickets, create_ticket):
        server.add_tool(tool)
    return server


def main() -> None:
    import os

    os.environ.setdefault("PORT", "8765")
    build_server().run("streamable-http", host="0.0.0.0", port=int(os.environ["PORT"]))


if __name__ == "__main__":
    main()
