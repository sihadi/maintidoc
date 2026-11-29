"""Service applicatif : exécute le graphe, gère les fils d'approbation et le suivi."""

from __future__ import annotations

import logging
import time
import uuid
from typing import Any

from ..generation.vlm import ExtractiveFallback, VLMClient, get_vlm
from ..recherche.retriever import MultimodalRetriever
from ..schemas import AssistantResponse, TicketDraft, User
from ..security import issue_approval_token, ticket_content_hash
from ..tracking import log_run
from .graph import build_graph, state_to_response

log = logging.getLogger(__name__)


class ThreadAccessError(PermissionError):
    pass


class MaintiDocService:
    def __init__(self, retriever: MultimodalRetriever | None = None, vlm: VLMClient | None = None) -> None:
        from langgraph.checkpoint.memory import InMemorySaver

        self.retriever = retriever or MultimodalRetriever()
        self._auto_vlm = vlm is None
        self.vlm = vlm or get_vlm()
        self.checkpointer = InMemorySaver()  # partagé si le graphe est reconstruit : approbations conservées
        self.graph = build_graph(self.retriever, self.vlm, self.checkpointer)

    def _refresh_vlm(self) -> None:
        """En mode de repli, revérifie si le VLM est devenu disponible (ex. fin du `ollama pull`)."""
        if self._auto_vlm and isinstance(self.vlm, ExtractiveFallback):
            candidate = get_vlm()
            if not isinstance(candidate, ExtractiveFallback):
                log.info("VLM désormais disponible : %s", candidate.name)
                self.vlm = candidate
                self.graph = build_graph(self.retriever, self.vlm, self.checkpointer)

    def _config(self, thread_id: str) -> dict[str, Any]:
        return {"configurable": {"thread_id": thread_id}}

    def _respond(self, thread_id: str, kind: str, user: User, started: float) -> AssistantResponse:
        snapshot = self.graph.get_state(self._config(thread_id))
        pending = None
        for task in snapshot.tasks:
            if task.interrupts:
                pending = task.interrupts[0].value
        response = state_to_response(snapshot.values, thread_id, pending)
        response.run["wall_time_s"] = round(time.perf_counter() - started, 2)
        log_run(kind, user=user.username, metrics={
            "latency_s": response.run["wall_time_s"], "auto_processing_s": response.run["elapsed_s"],
            "model_calls": response.run["model_calls"], "mcp_calls": response.run["mcp_calls"],
            "citations": len(response.citations), "uncertainties": len(response.uncertainties),
        }, params={"status": response.status, "has_image": bool(snapshot.values.get("image")),
                   "trace": ">".join(response.run["trace"])})
        return response

    def ask(self, user: User, question: str, image: bytes | None = None) -> AssistantResponse:
        started = time.perf_counter()
        self._refresh_vlm()
        thread_id = uuid.uuid4().hex
        self.graph.invoke({"username": user.username, "question": question, "image": image,
                           "elapsed_s": 0.0, "trace": []}, self._config(thread_id))
        return self._respond(thread_id, "query", user, started)

    def decide(self, user: User, thread_id: str, action: str, draft: TicketDraft | None = None) -> AssistantResponse:
        """Décision humaine sur le brouillon EXACT affiché.

        * approve : l'approbation est émise pour l'utilisateur et le hash du contenu en attente ;
                    si le contenu transmis diffère, il est traité comme une modification.
        * edit    : le contenu modifié est présenté à nouveau pour validation.
        * reject  : aucun ticket n'est créé.
        """
        started = time.perf_counter()
        snapshot = self.graph.get_state(self._config(thread_id))
        if snapshot.values.get("username") != user.username:
            raise ThreadAccessError("Ce brouillon n'appartient pas à l'utilisateur courant.")
        pending = next((t.interrupts[0].value for t in snapshot.tasks if t.interrupts), None)
        if pending is None:
            raise ValueError("Aucune approbation en attente pour ce fil.")
        from langgraph.types import Command

        current = TicketDraft.model_validate(pending["draft"])
        resume: dict[str, Any] = {"action": action}
        if action == "approve":
            if draft is not None and ticket_content_hash(draft) != ticket_content_hash(current):
                resume = {"action": "edit", "draft": draft.model_dump()}
            else:
                resume["approval_token"] = issue_approval_token(user, current)
        elif action == "edit":
            if draft is None:
                raise ValueError("Une modification doit fournir le nouveau contenu du ticket.")
            resume["draft"] = draft.model_dump()
        elif action != "reject":
            raise ValueError(f"Action inconnue : {action}")
        self.graph.invoke(Command(resume=resume), self._config(thread_id))
        return self._respond(thread_id, "ticket_decision", user, started)
