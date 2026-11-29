"""Recherche multimodale (§4.2) : plusieurs listes classées, fusion RRF, reranking.

Listes produites (toutes filtrées par les groupes de l'utilisateur) :
  * ``dense``      – BGE-M3 sur les passages, tableaux, descriptions et transcriptions ;
  * ``dense_eq``   – idem restreint à l'équipement identifié (désambiguïsation Trilogy / Radical-7…) ;
  * ``lexical``    – correspondance exacte des codes d'alarme (« 140 », « E-07 »…) ;
  * ``clip_text``  – la question projetée dans l'espace CLIP pour retrouver figures, photos, trames ;
  * ``clip_image`` – la photo jointe comparée aux figures / photos / trames indexées.
"""

from __future__ import annotations

import logging
from collections.abc import Callable
from dataclasses import dataclass, field

from ..config import get_settings
from ..equipment import detect_equipment, extract_codes
from ..indexation.encoders import get_clip_encoder, get_reranker, get_text_encoder
from ..indexation.index import VectorIndex
from ..schemas import Element, Evidence, User

log = logging.getLogger(__name__)


def reciprocal_rank_fusion(rankings: dict[str, list[str]], k: int = 60,
                           weights: dict[str, float] | None = None) -> dict[str, float]:
    scores: dict[str, float] = {}
    for name, ranking in rankings.items():
        weight = (weights or {}).get(name, 1.0)
        for rank, key in enumerate(ranking, start=1):
            scores[key] = scores.get(key, 0.0) + weight / (k + rank)
    return scores


def rerank_text(element: Element) -> str:
    """Texte présenté au reranker : contexte du document + contenu."""
    head = f"{element.title} ({', '.join(element.equipement_ids)})" if element.equipement_ids else element.title
    return f"{head}\n{element.text}"[:1500]


@dataclass
class RetrievalResult:
    evidence: list[Evidence]
    equipment_ids: list[str] = field(default_factory=list)
    channels: dict[str, int] = field(default_factory=dict)


class MultimodalRetriever:
    def __init__(self, index: VectorIndex | None = None, text_encoder=None, clip_encoder=None,
                 reranker: object | None | Callable = "default") -> None:
        self.index = index or VectorIndex()
        self._text_encoder = text_encoder
        self._clip_encoder = clip_encoder
        self._reranker = reranker

    @property
    def text_encoder(self):
        return self._text_encoder or get_text_encoder()

    @property
    def clip_encoder(self):
        return self._clip_encoder or get_clip_encoder()

    @property
    def reranker(self):
        return get_reranker() if self._reranker == "default" else self._reranker

    def search(self, query: str, user: User, image: bytes | None = None, equipment_ids: list[str] | None = None,
               top_k: int | None = None) -> RetrievalResult:
        settings = get_settings()
        top_k = top_k or settings.top_k
        n = settings.candidates_per_list
        equipment_ids = equipment_ids or detect_equipment(query)
        base_filter = self.index.build_filter(user.groups)
        rankings: dict[str, list[str]] = {}
        pool: dict[str, Element] = {}

        def add(name: str, hits: list[tuple[Element, float]] | list[Element]) -> None:
            keys = []
            for hit in hits:
                element = hit[0] if isinstance(hit, tuple) else hit
                pool.setdefault(element.element_id, element)
                keys.append(element.element_id)
            if keys:
                rankings[name] = keys

        query_vector = self.text_encoder.encode([query])[0].tolist()
        add("dense", self.index.search(self.index.text_collection, query_vector, base_filter, n))
        if equipment_ids:
            add("dense_eq", self.index.search(self.index.text_collection, query_vector,
                                              self.index.build_filter(user.groups, equipment_ids), n))
        for code in extract_codes(query)[:3]:
            add(f"lexical:{code}", self.index.scroll_text(
                self.index.build_filter(user.groups, equipment_ids or None, text_match=code), 15))

        try:
            clip = self.clip_encoder
            add("clip_text", self.index.search(self.index.image_collection, clip.encode_texts([query])[0].tolist(),
                                               base_filter, 15))
            if image:
                add("clip_image", self.index.search(self.index.image_collection,
                                                    clip.encode_image_bytes(image).tolist(), base_filter, 15))
        except Exception as error:  # noqa: BLE001 - la recherche visuelle ne doit pas bloquer la réponse
            log.warning("Recherche visuelle indisponible : %s", error)

        weights = {"dense_eq": 1.3, "clip_image": 1.2}
        weights.update({name: 1.5 for name in rankings if name.startswith("lexical:")})
        fused = reciprocal_rank_fusion(rankings, settings.rrf_k, weights)
        candidates = sorted(fused, key=fused.get, reverse=True)[: max(top_k * 4, 24)]

        evidence = [Evidence(element=pool[key], score=fused[key],
                             channels=[name for name, ranking in rankings.items() if key in ranking])
                    for key in candidates]
        reranker = self.reranker
        if reranker is not None and evidence:
            scores = reranker.score(query, [rerank_text(ev.element) for ev in evidence])
            for ev, score in zip(evidence, scores, strict=True):
                ev.rerank_score = score
            # Les éléments visuels sans texte ne sont pas pénalisés par le reranker textuel.
            evidence.sort(key=lambda ev: (ev.rerank_score if len(ev.element.text) > 60 else 0.0, ev.score),
                          reverse=True)

        # Diversité : au plus 2 éléments par page, et une place réservée au meilleur visuel.
        selected: list[Evidence] = []
        per_page: dict[tuple, int] = {}
        for ev in evidence:
            key = (ev.element.document_id, ev.element.page, ev.element.start_s // 60 if ev.element.start_s else None)
            if per_page.get(key, 0) >= 2:
                continue
            per_page[key] = per_page.get(key, 0) + 1
            selected.append(ev)
            if len(selected) >= top_k:
                break
        if not any(ev.element.asset_key for ev in selected):
            visual = next((ev for ev in evidence if ev.element.asset_key), None)
            if visual is not None:
                if len(selected) >= top_k:
                    selected.pop()
                selected.append(visual)
        return RetrievalResult(evidence=selected, equipment_ids=equipment_ids,
                               channels={name: len(r) for name, r in rankings.items()})
