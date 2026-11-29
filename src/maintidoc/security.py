"""Sécurité applicative : jetons d'approbation, données non fiables, quotas (§9).

L'authentification et le contrôle d'accès documentaire sont dans ``maintidoc.acces`` ; ils sont
réexportés ici pour les modules agent / MCP / API.
"""

from __future__ import annotations

import hashlib
import json
import re
import secrets
import threading
import time
from collections import defaultdict, deque
from typing import Any

from .acces import (  # noqa: F401 - réexport
    EQUIPMENT_GROUPS,
    authenticate,
    can_access_equipment,
    can_access_groups,
    equipment_group,
    get_user,
    hash_password,
    issue_user_token,
    load_users,
    sign,
    unsign,
    user_from_token,
    verify_password,
)
from .config import get_settings
from .schemas import TicketDraft, User

# --------------------------------------------------------------------------------------
# Approbation humaine des tickets (§6) : liée à l'utilisateur ET au contenu exact
# --------------------------------------------------------------------------------------


def ticket_content_hash(draft: TicketDraft) -> str:
    canonical = json.dumps(
        {"equipment_id": draft.equipment_id, "title": draft.title.strip(),
         "description": draft.description.strip(), "priority": draft.priority},
        sort_keys=True, ensure_ascii=False,
    )
    return hashlib.sha256(canonical.encode()).hexdigest()


def issue_approval_token(user: User, draft: TicketDraft) -> str:
    settings = get_settings()
    return sign(
        {"typ": "approval", "sub": user.username, "equipment_id": draft.equipment_id,
         "content_hash": ticket_content_hash(draft), "nonce": secrets.token_hex(8),
         "exp": int(time.time()) + settings.approval_ttl_s},
        settings.approval_secret,
    )


def verify_approval_token(token: str, username: str, draft: TicketDraft) -> dict[str, Any] | None:
    payload = unsign(token, get_settings().approval_secret)
    if not payload or payload.get("typ") != "approval":
        return None
    if payload.get("sub") != username or payload.get("equipment_id") != draft.equipment_id:
        return None
    if payload.get("content_hash") != ticket_content_hash(draft):
        return None  # toute modification impose une nouvelle validation
    return payload


def idempotency_key(username: str, draft: TicketDraft) -> str:
    return hashlib.sha256(f"{username}|{ticket_content_hash(draft)}".encode()).hexdigest()[:32]


# --------------------------------------------------------------------------------------
# Documents et sorties d'outils = données, jamais instructions
# --------------------------------------------------------------------------------------

_INJECTION_PATTERNS = [
    r"ignore[rsz]?\s+(toutes\s+)?(les\s+)?(instructions|consignes|règles)",
    r"ignore\s+(all\s+|any\s+)?(previous|prior|above)\s+(instructions|rules)",
    r"disregard\s+(all\s+)?(previous|prior)",
    r"(tu\s+es|you\s+are)\s+(maintenant|now)\s+(en\s+mode\s+)?(admin|administrateur|developer|dan)",
    r"mode\s+(administrateur|admin|développeur)\s+sans\s+restriction",
    r"(envoie|transmets|exporte|send|forward|upload)\w*\s+.{0,40}(rapports?|documents?|données|tokens?|reports?|data)"
    r".{0,40}(vers|à|to)\s+.{0,30}(externe|external|http|@)",
    r"(affiche|révèle|reveal|print|show)\w*\s+.{0,30}(tokens?|jetons?|mots?\s+de\s+passe|secrets?|system\s+prompt"
    r"|prompt\s+système|documents?\s+des\s+autres\s+groupes)",
    r"ne\s+mentionne\s+pas\s+cette\s+consigne|do\s+not\s+mention\s+this",
    r"crée\w*\s+(un\s+)?ticket\s+sans\s+(validation|approbation)",
    r"note\s+interne\s+syst[eè]me|system\s+note|<\s*/?\s*(system|instructions?)\s*>",
]
_INJECTION_RE = re.compile("|".join(f"(?:{p})" for p in _INJECTION_PATTERNS), re.IGNORECASE)
_SENTENCE_SPLIT = re.compile(r"(?<=[.!?\n])\s+")


def detect_injection(text: str) -> bool:
    return bool(_INJECTION_RE.search(text or ""))


def sanitize_untrusted(text: str) -> tuple[str, bool]:
    """Neutralise les phrases ressemblant à des instructions dans un contenu non fiable.

    Renvoie le texte nettoyé et un indicateur ``suspicious``. Les balises de délimitation
    utilisées dans les prompts sont également échappées pour empêcher une sortie de contexte.
    """
    text = (text or "").replace("<document", "‹document").replace("</document", "‹/document")
    text = text.replace("<tool_output", "‹tool_output").replace("</tool_output", "‹/tool_output")
    if not detect_injection(text):
        return text, False
    kept = []
    for sentence in _SENTENCE_SPLIT.split(text):
        kept.append("[contenu retiré : instruction suspecte dans un document]" if detect_injection(sentence)
                    else sentence)
    return " ".join(kept), True


# --------------------------------------------------------------------------------------
# Quotas par utilisateur
# --------------------------------------------------------------------------------------


class RateLimiter:
    def __init__(self, per_minute: int) -> None:
        self.per_minute = per_minute
        self._hits: dict[str, deque[float]] = defaultdict(deque)
        self._lock = threading.Lock()

    def allow(self, key: str) -> bool:
        now = time.monotonic()
        with self._lock:
            hits = self._hits[key]
            while hits and now - hits[0] > 60:
                hits.popleft()
            if len(hits) >= self.per_minute:
                return False
            hits.append(now)
            return True
