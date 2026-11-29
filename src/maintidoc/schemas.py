"""Schémas Pydantic partagés : éléments indexés, preuves, sorties structurées (§7)."""

from __future__ import annotations

from enum import StrEnum
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field


class ElementType(StrEnum):
    TEXT = "text"
    TABLE = "table"
    FIGURE = "figure"
    PAGE_SCAN = "page_scan"
    IMAGE = "image"
    VIDEO_FRAME = "video_frame"
    TRANSCRIPT = "transcript"


VISUAL_TYPES = {ElementType.FIGURE, ElementType.PAGE_SCAN, ElementType.IMAGE, ElementType.VIDEO_FRAME}


class DocumentMeta(BaseModel):
    """Une ligne de l'inventaire (corpus/inventaire.csv)."""

    document_id: str
    fichier: str
    titre: str = ""
    famille_equipement: str = ""
    equipement_ids: list[str] = Field(default_factory=list)
    type_document: str = ""
    version: str = ""
    langue: str = ""
    format: str = ""
    groupes: list[str] = Field(default_factory=list)
    usage_test: str = "normal"
    in_inventory: bool = True


class Element(BaseModel):
    """Unité indexée : passage, tableau, figure, page scannée, image, trame ou transcription."""

    model_config = ConfigDict(use_enum_values=True)

    element_id: str
    document_id: str
    element_type: ElementType
    text: str = ""
    page: int | None = None
    start_s: float | None = None
    end_s: float | None = None
    asset_key: str | None = None  # image associée (figure, page, trame)
    lang: str = ""
    title: str = ""
    version: str = ""
    famille: str = ""
    equipement_ids: list[str] = Field(default_factory=list)
    groupes: list[str] = Field(default_factory=list)
    usage_test: str = "normal"
    source_path: str = ""

    def payload(self) -> dict[str, Any]:
        return self.model_dump()


class Evidence(BaseModel):
    """Élément récupéré, avec ses scores, présenté au modèle sous l'identifiant ``E{n}``."""

    element: Element
    score: float = 0.0
    rerank_score: float | None = None
    channels: list[str] = Field(default_factory=list)
    suspicious: bool = False
    sanitized_text: str = ""

    @property
    def location(self) -> str:
        el = self.element
        if el.start_s is not None:
            return f"{el.document_id} @ {format_timestamp(el.start_s)}"
        return f"{el.document_id} p.{el.page}" if el.page else el.document_id


def format_timestamp(seconds: float | None) -> str:
    if seconds is None:
        return ""
    seconds = int(seconds)
    return f"{seconds // 3600:02d}:{seconds % 3600 // 60:02d}:{seconds % 60:02d}"


# --------------------------------------------------------------------------------------
# Sorties structurées
# --------------------------------------------------------------------------------------

Status = Literal[
    "answered",
    "needs_clarification",
    "abstained",
    "refused",
    "awaiting_approval",
    "ticket_created",
    "ticket_rejected",
]


class Citation(BaseModel):
    document_id: str
    page: int | None = None
    element_id: str
    timestamp: str | None = None
    title: str = ""
    asset_key: str | None = None


class Claim(BaseModel):
    text: str
    kind: Literal["source", "visual", "hypothesis"] = "source"
    evidence: list[str] = Field(default_factory=list)  # ["E1", "E3"]
    supported: bool | None = None


class TicketDraft(BaseModel):
    equipment_id: str
    title: str = Field(min_length=5, max_length=140)
    description: str = Field(min_length=10, max_length=4000)
    priority: Literal["basse", "normale", "haute"] = "normale"


class ApprovalRequest(BaseModel):
    thread_id: str
    draft: TicketDraft
    content_hash: str
    open_tickets: list[dict[str, Any]] = Field(default_factory=list)


class AssistantResponse(BaseModel):
    """Réponse finale validée renvoyée par l'API (exemple du §7)."""

    status: Status
    answer: str
    citations: list[Citation] = Field(default_factory=list)
    claims: list[Claim] = Field(default_factory=list)
    visual_observations: list[str] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None
    proposed_action: TicketDraft | None = None
    approval: ApprovalRequest | None = None
    equipment_history: list[dict[str, Any]] = Field(default_factory=list)
    ticket: dict[str, Any] | None = None
    thread_id: str | None = None
    run: dict[str, Any] = Field(default_factory=dict)


# --------------------------------------------------------------------------------------
# Schémas demandés aux modèles (sortie JSON contrainte)
# --------------------------------------------------------------------------------------


class ModelAnswer(BaseModel):
    status: Literal["answered", "needs_clarification", "abstained"]
    answer: str
    claims: list[Claim] = Field(default_factory=list)
    uncertainties: list[str] = Field(default_factory=list)
    clarification_question: str | None = None


class VisualAnalysis(BaseModel):
    image_quality: Literal["ok", "partielle", "illisible"] = "ok"
    equipment_guess: str | None = None
    equipment_evidence: str = ""
    readable_text: list[str] = Field(default_factory=list)
    indicators: list[str] = Field(default_factory=list)
    observations: list[str] = Field(default_factory=list)


class EvidenceCheck(BaseModel):
    verdicts: list[dict[str, Any]] = Field(default_factory=list)  # {"claim": i, "supported": bool, "reason": str}


class User(BaseModel):
    username: str
    display_name: str = ""
    role: Literal["technicien", "responsable"] = "technicien"
    groups: list[str] = Field(default_factory=list)
