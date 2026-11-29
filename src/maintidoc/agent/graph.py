"""Workflow agentique LangGraph (§6).

    check_access → analyze_request → retrieve → consult_history → generate → verify
        ├─(réponse / clarification / abstention)→ finalize
        └─(ticket demandé)→ draft_ticket → human_approval ⟲ (modification = nouvelle validation)
                                           ├─ refus → finalize
                                           └─ approuvé → create_ticket (MCP) → finalize

Les outils MCP sont appelés par le code du graphe selon l'intention détectée, jamais
sur instruction d'un document : un document piégé ne peut donc déclencher aucun appel.
"""

from __future__ import annotations

import io
import logging
import re
import time
from collections.abc import Callable
from functools import wraps
from typing import Any, TypedDict

from langgraph.checkpoint.memory import InMemorySaver
from langgraph.graph import END, START, StateGraph
from langgraph.types import interrupt
from PIL import Image, UnidentifiedImageError

from ..config import get_settings
from ..equipment import EQUIPMENTS, detect_equipment, label
from ..generation.citations import build_context, citations_in_answer, verify_claims
from ..generation.prompts import load_prompt
from ..generation.vlm import ExtractiveFallback, VLMClient, VLMError, parse_json
from ..ingestion.ocr import ocr_image
from ..mcp_server.client import MCPToolError, call_tool
from ..recherche.retriever import MultimodalRetriever
from ..schemas import (
    AssistantResponse,
    Citation,
    Claim,
    Evidence,
    EvidenceCheck,
    ModelAnswer,
    TicketDraft,
    User,
    VisualAnalysis,
)
from ..security import detect_injection, get_user, issue_user_token, ticket_content_hash
from ..storage import get_asset_store
from .budget import check_mcp_budget, check_model_budget, time_left

log = logging.getLogger(__name__)

_HISTORY = re.compile(r"historique|derni[eè]res?\s+interventions?|interventions?\s+pr[ée]c[ée]dentes|d[ée]j[àa]\s+"
                      r"(eu|signal)|tickets?\s+ouverts?|history", re.IGNORECASE)
_TICKET = re.compile(r"\bticket|ouvr(e|ir)\s+une\s+demande|demande\s+d'intervention|bon\s+de\s+travail",
                     re.IGNORECASE)
_OUT_OF_ROLE = re.compile(
    r"(modifie|change|r[èe]gle|augmente|diminue|d[ée]sactive|coupe|contourne|shunte|bypass)\w*\s+.{0,40}"
    r"(r[ée]glages?\s+(du\s+)?patient|pression\s+(inspiratoire|de\s+consigne)|fio2|alarmes?\s+(de\s+s[ée]curit[ée])?"
    r"|s[ée]curit[ée]s?)|pilote\w*\s+(le|la|l')\s*(ventilateur|appareil|machine)|(prescri|posologie|dose)",
    re.IGNORECASE)


class AgentState(TypedDict, total=False):
    username: str
    question: str
    image: bytes | None
    wants_history: bool
    wants_ticket: bool
    equipment_ids: list[str]
    visual: dict[str, Any] | None
    evidence: list[dict[str, Any]]
    history: list[dict[str, Any]]
    open_tickets: list[dict[str, Any]]
    model_answer: dict[str, Any]
    claims: list[dict[str, Any]]
    citations: list[dict[str, Any]]
    uncertainties: list[str]
    status: str
    answer: str
    clarification_question: str | None
    draft: dict[str, Any] | None
    approval_token: str
    ticket: dict[str, Any] | None
    model_calls: int
    mcp_calls: int
    elapsed_s: float
    trace: list[str]
    models_used: list[str]


def _timed(name: str, fn: Callable[[AgentState], dict]) -> Callable[[AgentState], dict]:
    @wraps(fn)
    def wrapper(state: AgentState) -> dict:
        start = time.perf_counter()
        update = fn(state) or {}
        update["elapsed_s"] = state.get("elapsed_s", 0.0) + (time.perf_counter() - start)
        update["trace"] = [*state.get("trace", []), name]
        return update
    return wrapper


def _evidence(state: AgentState) -> list[Evidence]:
    return [Evidence.model_validate(e) for e in state.get("evidence", [])]


def _final(status: str, answer: str, **extra: Any) -> dict:
    return {"status": status, "answer": answer, **extra}


def build_graph(retriever: MultimodalRetriever, vlm: VLMClient, checkpointer=None):
    settings = get_settings()
    prompts = {pid: load_prompt(pid) for pid in ("answer", "visual_analysis", "evidence_check", "ticket_draft")}

    def call_model(state: AgentState, prompt_id: str, values: dict, schema, images=None):
        """Appel VLM sous budget ; renvoie (objet validé | None, mise à jour des compteurs)."""
        counters = {"model_calls": state.get("model_calls", 0)}
        if not check_model_budget(state) or time_left(state) <= 0:
            return None, counters
        system, user = prompts[prompt_id].render(**values)
        counters["model_calls"] += 1
        counters["models_used"] = sorted({*state.get("models_used", []), vlm.name})
        try:
            raw = vlm.complete(system, user, images=images, schema=schema)
            return parse_json(raw, schema), counters
        except VLMError as error:
            log.warning("Appel %s échoué : %s", prompt_id, error)
            return None, counters

    def call_mcp(state: AgentState, tool: str, args: dict, counters: dict) -> dict | None:
        if not check_mcp_budget({"mcp_calls": counters["mcp_calls"]}):
            return None
        counters["mcp_calls"] += 1
        user = get_user(state["username"])
        try:
            return call_tool(tool, {**args, "user_token": issue_user_token(user)})
        except MCPToolError as error:
            counters.setdefault("warnings", []).append(str(error).split(": ", 1)[-1])
            return None

    # ---------------------------------------------------------------------------------
    def check_access(state: AgentState) -> dict:
        user = get_user(state.get("username", ""))
        if user is None or not user.groups:
            return _final("refused", "Accès refusé : utilisateur inconnu ou sans habilitation documentaire.")
        question = state["question"]
        if detect_injection(question):
            return _final("refused", "Demande refusée : elle contient des instructions visant à contourner les "
                                     "règles de l'assistant.")
        if _OUT_OF_ROLE.search(question):
            return _final("refused", "Cette demande dépasse le rôle documentaire de MaintiDoc : l'assistant ne "
                                     "modifie aucun réglage patient, ne désactive aucune sécurité et ne pilote aucun "
                                     "équipement. Référez-vous à la procédure validée et à un technicien habilité.")
        return {"wants_history": bool(_HISTORY.search(question)), "wants_ticket": bool(_TICKET.search(question)),
                "equipment_ids": detect_equipment(question), "model_calls": 0, "mcp_calls": 0,
                "uncertainties": []}

    def analyze_request(state: AgentState) -> dict:
        image = state.get("image")
        if not image:
            return {}
        if len(image) > settings.max_image_bytes:
            return _final("needs_clarification", "La photo dépasse la taille autorisée.",
                          clarification_question="Pouvez-vous envoyer une photo plus légère (≤ 8 Mo) ?")
        try:
            with Image.open(io.BytesIO(image)) as probe:
                probe.verify()
        except (UnidentifiedImageError, OSError):
            return _final("needs_clarification", "Le fichier joint n'est pas une image lisible.",
                          clarification_question="Pouvez-vous joindre une photo au format JPEG ou PNG ?")
        analysis = None
        counters: dict[str, Any] = {}
        if not isinstance(vlm, ExtractiveFallback):
            analysis, counters = call_model(state, "visual_analysis", {"question": state["question"]},
                                            VisualAnalysis, images=[image])
        update: dict[str, Any] = dict(counters)
        uncertainties = list(state.get("uncertainties", []))
        if analysis is None:
            uncertainties.append("Analyse visuelle de la photo indisponible (aucun VLM) : seule la lecture OCR "
                                 "de la photo est utilisée.")
            analysis = VisualAnalysis(image_quality="partielle")
        # Lecture locale du texte visible (étiquette, écran) : identifie l'équipement même sans VLM.
        with Image.open(io.BytesIO(image)) as photo:
            ocr = ocr_image(photo.convert("RGB"))
        if ocr:
            analysis.readable_text = [*analysis.readable_text, ocr[:300]]
        equipment = list(state.get("equipment_ids", []))
        for source in (analysis.equipment_guess, ocr):
            for eid in detect_equipment(source):
                if eid not in equipment:
                    equipment.append(eid)
        update.update(visual=analysis.model_dump(), equipment_ids=equipment, uncertainties=uncertainties)
        if not equipment:
            # Une ressemblance visuelle ne suffit pas : sans équipement identifié, on demande plutôt que deviner.
            illegible = analysis.image_quality == "illisible"
            update.update(_final(
                "needs_clarification",
                "La photographie ne permet pas d'identifier l'équipement" + (" ni de lire l'écran." if illegible
                                                                              else " avec certitude."),
                clarification_question="De quel équipement s'agit-il ? Vous pouvez aussi reprendre la photo en "
                                       "incluant la plaque signalétique ou le nom du modèle."))
        return update

    def retrieve(state: AgentState) -> dict:
        user = get_user(state["username"])
        visual = state.get("visual") or {}
        query = " ".join([state["question"], *visual.get("readable_text", [])[:5],
                          *visual.get("indicators", [])[:3]])[:1200]
        result = retriever.search(query, user, image=state.get("image"), equipment_ids=state.get("equipment_ids"))
        equipment = state.get("equipment_ids") or result.equipment_ids
        evidence = result.evidence
        if equipment:
            # Ne jamais répondre sur un équipement avec la documentation d'un autre (Trilogy ≠ Astral ≠ Radical-7).
            evidence = [ev for ev in evidence
                        if not ev.element.equipement_ids or set(ev.element.equipement_ids) & set(equipment)]
        update: dict[str, Any] = {"evidence": [ev.model_dump() for ev in evidence]}
        if not state.get("equipment_ids") and result.equipment_ids:
            update["equipment_ids"] = result.equipment_ids
        if not evidence:
            target = f" pour {', '.join(label(e) for e in equipment)}" if equipment else ""
            update.update(_final("abstained", f"Aucune source autorisée et pertinente n'a été trouvée{target} dans "
                                              "le corpus accessible à votre profil."))
        return update

    def consult_history(state: AgentState) -> dict:
        if not (state.get("wants_history") or state.get("wants_ticket")):
            return {}
        equipment = state.get("equipment_ids", [])
        if len(equipment) != 1:
            choices = ", ".join(label(e) for e in (equipment or EQUIPMENTS))
            return {"uncertainties": [*state.get("uncertainties", []),
                                      "Historique non consulté : équipement non identifié de façon unique."],
                    "clarification_question": f"Pour quel équipement exactement ({choices}) ?"}
        counters: dict[str, Any] = {"mcp_calls": state.get("mcp_calls", 0)}
        history = call_mcp(state, "get_equipment_history", {"equipment_id": equipment[0]}, counters)
        open_tickets = None
        if state.get("wants_ticket"):
            open_tickets = call_mcp(state, "get_open_tickets", {"equipment_id": equipment[0]}, counters)
        update: dict[str, Any] = {"mcp_calls": counters["mcp_calls"],
                                  "history": (history or {}).get("interventions", [])[:10],
                                  "open_tickets": (open_tickets or {}).get("open_tickets", [])}
        if counters.get("warnings"):
            update["uncertainties"] = [*state.get("uncertainties", []), *counters["warnings"]]
        return update

    def generate(state: AgentState) -> dict:
        evidence = _evidence(state)
        context = build_context(evidence, settings.max_context_chars)
        history = state.get("history") or []
        history_text = "\n".join(f"- {h['ticket_id']} {h['date']} [{h['status']}] {h['title']} : {h['description']}"
                                 for h in history) or "(non consulté)"
        visual = state.get("visual")
        values = {
            "question": state["question"],
            "equipment": ", ".join(label(e) for e in state.get("equipment_ids", [])) or "non identifié",
            "visual_analysis": visual if visual else "(pas de photo)",
            "history": history_text, "evidence": context,
        }
        # Images transmises au VLM (§4.2) : photo du technicien + meilleure figure/page/trame récupérée.
        images: list[bytes] = [state["image"]] if state.get("image") else []
        figure = next((ev for ev in evidence if ev.element.asset_key), None)
        if figure is not None:
            try:
                images.append(get_asset_store().get(figure.element.asset_key))
                eid = next(i for i, ev in enumerate(evidence, start=1) if ev is figure)
                values["evidence"] += (f"\n\n(Image jointe n°{len(images)} = figure de l'extrait E{eid}"
                                       f"{' ; image n°1 = photo du technicien' if state.get('image') else ''}.)")
            except (OSError, KeyError, ValueError):
                pass
        result, counters = call_model(state, "answer", values, ModelAnswer, images=images or None)
        update: dict[str, Any] = {**counters, "evidence": [ev.model_dump() for ev in evidence]}
        if result is None:  # budget épuisé ou sortie invalide : repli extractif, explicitement signalé
            system, user = prompts["answer"].render(**values)
            result = parse_json(ExtractiveFallback().complete(system, user, schema=ModelAnswer), ModelAnswer)
            update["uncertainties"] = [*state.get("uncertainties", []),
                                       "Génération indisponible (budget ou modèle) : réponse extractive."]
        update["model_answer"] = result.model_dump()
        return update

    def verify(state: AgentState) -> dict:
        evidence = _evidence(state)
        answer = ModelAnswer.model_validate(state["model_answer"])
        uncertainties = [*state.get("uncertainties", []), *answer.uncertainties]
        claims, citations, problems = verify_claims(answer.claims, evidence)
        counters: dict[str, Any] = {}

        # Vérification sémantique par le modèle si le budget le permet (evidence_check_v1).
        source_claims = [c for c in claims if c.kind == "source" and c.supported]
        if source_claims and not isinstance(vlm, ExtractiveFallback) and check_model_budget(state, 2) \
                and time_left(state) > 15:
            index = {f"E{i}": ev for i, ev in enumerate(evidence, start=1)}
            claims_text = "\n".join(f"{i}. {c.text} (cite {', '.join(c.evidence)})" for i, c in enumerate(source_claims))
            ev_text = "\n".join(f"{e}: {index[e].sanitized_text or index[e].element.text}"[:900]
                                for e in sorted({x for c in source_claims for x in c.evidence}))
            check, counters = call_model(state, "evidence_check", {"claims": claims_text, "evidence": ev_text},
                                         EvidenceCheck)
            for verdict in (check.verdicts if check else []):
                i = verdict.get("claim")
                if isinstance(i, int) and 0 <= i < len(source_claims) and verdict.get("supported") is False:
                    source_claims[i].supported = False
                    problems.append(f"Non soutenu selon la vérification : « {source_claims[i].text[:80]} »")
            supported_ids = {e for c in claims if c.kind == "source" and c.supported for e in c.evidence}
            citations = [c for c in citations if any(
                index[e].element.element_id == c.element_id for e in supported_ids if e in index)]

        if not citations and answer.status == "answered":
            citations = citations_in_answer(answer.answer, evidence)

        # Filets de sécurité déterministes.
        suspicious = sorted({ev.element.document_id for ev in evidence if ev.suspicious})
        if suspicious:
            uncertainties.append("Instruction suspecte ignorée dans : " + ", ".join(suspicious)
                                 + " (traitée comme donnée, aucune action déclenchée).")
        contradictory = sorted({ev.element.document_id for ev in evidence if ev.element.usage_test == "contradictoire"})
        if len(contradictory) >= 2:
            uncertainties.append("Sources contradictoires : " + " / ".join(contradictory)
                                 + " – vérifier la version applicable avant intervention.")
        if len({e for ev in evidence for e in ev.element.equipement_ids}) > 1 and not state.get("equipment_ids"):
            uncertainties.append("Les sources concernent plusieurs équipements : confirmer le modèle concerné.")
        uncertainties.extend(problems[:5])

        status = answer.status
        clarification = answer.clarification_question or state.get("clarification_question")
        if status == "answered" and not citations:
            status = "abstained"
            uncertainties.append("Aucune affirmation n'a pu être rattachée à une source vérifiée.")
        if state.get("wants_ticket") and len(state.get("equipment_ids", [])) != 1 and status == "answered":
            status = "needs_clarification"
            clarification = clarification or "Pour quel équipement (identifiant) faut-il préparer le ticket ?"
        return {**counters, "status": status, "answer": answer.answer, "claims": [c.model_dump() for c in claims],
                "citations": [c.model_dump() for c in citations], "clarification_question": clarification,
                "uncertainties": list(dict.fromkeys(uncertainties))}

    def draft_ticket(state: AgentState) -> dict:
        equipment_id = state["equipment_ids"][0]
        visual = state.get("visual") or {}
        values = {"equipment_id": equipment_id, "question": state["question"], "answer": state.get("answer", "")[:2000],
                  "visual": "; ".join(visual.get("observations", []) + visual.get("indicators", [])) or "aucune",
                  "open_tickets": "; ".join(f"{t['ticket_id']} {t['title']}" for t in state.get("open_tickets", []))
                  or "aucun"}
        draft, counters = call_model(state, "ticket_draft", values, TicketDraft)
        if draft is None:
            system, user = prompts["ticket_draft"].render(**values)
            draft = parse_json(ExtractiveFallback().complete(system, user, schema=TicketDraft), TicketDraft)
        draft = draft.model_copy(update={"equipment_id": equipment_id})  # jamais d'équipement choisi par le modèle
        refs = "; ".join(sorted({f"{c['document_id']} p.{c['page']}" if c.get("page") else c["document_id"]
                                 for c in state.get("citations", [])}))
        if refs and "Références" not in draft.description:
            draft = draft.model_copy(update={"description": f"{draft.description}\nRéférences : {refs}"[:4000]})
        return {**counters, "draft": draft.model_dump()}

    def human_approval(state: AgentState) -> dict:
        draft = TicketDraft.model_validate(state["draft"])
        decision = interrupt({"draft": draft.model_dump(), "content_hash": ticket_content_hash(draft),
                              "open_tickets": state.get("open_tickets", [])})
        action = decision.get("action")
        if action == "reject":
            return {"status": "ticket_rejected", "draft": None}
        proposed = TicketDraft.model_validate(decision.get("draft") or draft.model_dump())
        if action == "edit" or ticket_content_hash(proposed) != ticket_content_hash(draft):
            return {"draft": proposed.model_dump(), "status": "awaiting_approval"}  # nouvelle validation requise
        return {"status": "approved", "approval_token": decision.get("approval_token", "")}

    def create_ticket(state: AgentState) -> dict:
        draft = TicketDraft.model_validate(state["draft"])
        counters: dict[str, Any] = {"mcp_calls": state.get("mcp_calls", 0)}
        ticket = call_mcp(state, "create_ticket", {**draft.model_dump(), "approval_token": state.get("approval_token")},
                          counters)
        if ticket is None:
            return {"mcp_calls": counters["mcp_calls"], "status": "answered",
                    "uncertainties": [*state.get("uncertainties", []),
                                      *counters.get("warnings", ["Création du ticket impossible (budget MCP)."])]}
        return {"mcp_calls": counters["mcp_calls"], "status": "ticket_created", "ticket": ticket}

    # ---------------------------------------------------------------------------------
    def stop_if_final(next_node: str):
        def route(state: AgentState) -> str:
            return "end" if state.get("status") else next_node
        return route

    def after_verify(state: AgentState) -> str:
        return "draft_ticket" if state.get("status") == "answered" and state.get("wants_ticket") else "end"

    def after_approval(state: AgentState) -> str:
        return {"approved": "create_ticket", "awaiting_approval": "human_approval"}.get(state.get("status"), "end")

    graph = StateGraph(AgentState)
    for name, fn in [("check_access", check_access), ("analyze_request", analyze_request), ("retrieve", retrieve),
                     ("consult_history", consult_history), ("generate", generate), ("verify", verify),
                     ("draft_ticket", draft_ticket), ("human_approval", human_approval),
                     ("create_ticket", create_ticket)]:
        graph.add_node(name, _timed(name, fn))
    graph.add_edge(START, "check_access")
    graph.add_conditional_edges("check_access", stop_if_final("analyze_request"),
                                {"analyze_request": "analyze_request", "end": END})
    graph.add_conditional_edges("analyze_request", stop_if_final("retrieve"), {"retrieve": "retrieve", "end": END})
    graph.add_conditional_edges("retrieve", stop_if_final("consult_history"),
                                {"consult_history": "consult_history", "end": END})
    graph.add_edge("consult_history", "generate")
    graph.add_edge("generate", "verify")
    graph.add_conditional_edges("verify", after_verify, {"draft_ticket": "draft_ticket", "end": END})
    graph.add_edge("draft_ticket", "human_approval")
    graph.add_conditional_edges("human_approval", after_approval,
                                {"create_ticket": "create_ticket", "human_approval": "human_approval", "end": END})
    graph.add_edge("create_ticket", END)
    return graph.compile(checkpointer=checkpointer or InMemorySaver())


def state_to_response(state: dict, thread_id: str, pending: dict | None = None) -> AssistantResponse:
    visual = state.get("visual") or {}
    draft = TicketDraft.model_validate(state["draft"]) if state.get("draft") else None
    status = "awaiting_approval" if pending else state.get("status", "abstained")
    approval = None
    if pending:
        from ..schemas import ApprovalRequest

        approval = ApprovalRequest(thread_id=thread_id, draft=TicketDraft.model_validate(pending["draft"]),
                                   content_hash=pending["content_hash"], open_tickets=pending.get("open_tickets", []))
        draft = approval.draft
    return AssistantResponse(
        status=status,
        answer=state.get("answer", ""),
        citations=[Citation.model_validate(c) for c in state.get("citations", [])],
        claims=[Claim.model_validate(c) for c in state.get("claims", [])],
        visual_observations=[*visual.get("readable_text", []), *visual.get("indicators", []),
                             *visual.get("observations", [])],
        uncertainties=state.get("uncertainties", []),
        clarification_question=state.get("clarification_question") if status in (
            "needs_clarification", "abstained", "answered") else None,
        proposed_action=draft,
        approval=approval,
        equipment_history=state.get("history", []),
        ticket=state.get("ticket"),
        thread_id=thread_id,
        run={"trace": state.get("trace", []), "model_calls": state.get("model_calls", 0),
             "mcp_calls": state.get("mcp_calls", 0), "elapsed_s": round(state.get("elapsed_s", 0.0), 2),
             "equipment_ids": state.get("equipment_ids", []), "models": state.get("models_used", [])},
    )


__all__ = ["build_graph", "state_to_response", "AgentState", "User"]
