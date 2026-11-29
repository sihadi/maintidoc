"""Recherche multimodale du livrable 2 (§2.3) : question texte (+ photo) → 5 meilleurs éléments sourcés.

Chaîne (le contrôle d'accès est appliqué en PREMIER, dans chaque requête Qdrant) :

    droits de l'utilisateur ─► filtre « groupes » ─┬─► recherche textuelle  (BGE-M3, collection texte)
                                                   ├─► recherche visuelle   (question → CLIP texte, collection images)
                                                   └─► recherche par photo  (photo → CLIP image, collection images)
                                                                 │
                                              fusion Reciprocal Rank Fusion (k = 60)
                                                                 │
                                    top 5 : document, page, type d'élément, extrait / miniature, score

Configurations comparées en évaluation (§2.5) :
  * ``texte``         – recherche textuelle seule (référence) ;
  * ``texte_images``  – textuelle + visuelle (+ photo) fusionnées par RRF (configuration du livrable 2) ;
  * ``avancee``       – au-delà du livrable : + canal lexical des codes d'alarme, canal restreint à
                        l'équipement détecté, reranker cross-encoder (``recherche.retriever``).
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict, dataclass, field
from typing import Literal

from ..config import get_settings
from ..indexation.index import VectorIndex
from ..schemas import Element, User, format_timestamp
from .retriever import reciprocal_rank_fusion

log = logging.getLogger(__name__)

Configuration = Literal["texte", "texte_images", "avancee"]
CONFIGURATIONS: tuple[str, ...] = ("texte", "texte_images", "avancee")


@dataclass
class ResultatRecherche:
    rang: int
    document_id: str
    titre: str
    page: int | None
    horodatage: str | None
    type_element: str
    element_id: str
    extrait: str
    miniature: str | None  # URL de l'API (contrôle d'accès revérifié à l'ouverture)
    score: float
    canaux: list[str] = field(default_factory=list)
    fichier: str = ""

    @property
    def reference(self) -> str:
        where = f"p.{self.page}" if self.page else (self.horodatage or "")
        return f"{self.document_id} {where}".strip()

    def to_dict(self) -> dict:
        return asdict(self) | {"reference": self.reference}


@dataclass
class ReponseRecherche:
    question: str
    utilisateur: str
    configuration: str
    resultats: list[ResultatRecherche]
    canaux: dict[str, int]
    duree_ms: int

    def to_dict(self) -> dict:
        return {"question": self.question, "utilisateur": self.utilisateur, "configuration": self.configuration,
                "canaux": self.canaux, "duree_ms": self.duree_ms, "resultats": [r.to_dict() for r in self.resultats]}


def _resultat(rang: int, element: Element, score: float, canaux: list[str]) -> ResultatRecherche:
    extrait = " ".join(element.text.split())
    return ResultatRecherche(
        rang=rang, document_id=element.document_id, titre=element.title, page=element.page,
        horodatage=format_timestamp(element.start_s) if element.start_s is not None else None,
        type_element=str(element.element_type), element_id=element.element_id,
        extrait=extrait[:300] + ("…" if len(extrait) > 300 else ""),
        miniature=f"/elements/{element.element_id}/image" if element.asset_key else None,
        score=round(score, 5), canaux=canaux, fichier=element.source_path,
    )


class MoteurRecherche:
    """Point d'entrée unique de la recherche (fonction, API ``POST /search`` et page Streamlit)."""

    def __init__(self, index: VectorIndex | None = None, text_encoder=None, clip_encoder=None,
                 reranker: object | None = "default") -> None:
        self.index = index or VectorIndex()
        self._text_encoder = text_encoder
        self._clip_encoder = clip_encoder
        self._reranker = reranker  # utilisé seulement par la configuration « avancee »

    @property
    def text_encoder(self):
        from ..indexation.encoders import get_text_encoder

        return self._text_encoder or get_text_encoder()

    @property
    def clip_encoder(self):
        from ..indexation.encoders import get_clip_encoder

        return self._clip_encoder or get_clip_encoder()

    def rechercher(self, question: str, utilisateur: User, photo: bytes | None = None,
                   configuration: Configuration = "texte_images", top_k: int = 5) -> ReponseRecherche:
        if configuration not in CONFIGURATIONS:
            raise ValueError(f"Configuration inconnue : {configuration}")
        debut = time.perf_counter()
        if configuration == "avancee":
            classement, canaux = self._avancee(question, utilisateur, photo, top_k)
        else:
            classement, canaux = self._fusion(question, utilisateur, photo, configuration, top_k)
        # Défense en profondeur : le filtre Qdrant a déjà exclu les autres groupes ; on revérifie quand même.
        if any(not set(utilisateur.groups) & set(el.groupes) for el, _, _ in classement):
            raise PermissionError("Résultat hors périmètre détecté : réponse bloquée.")
        resultats = [_resultat(i, el, score, ch) for i, (el, score, ch) in enumerate(classement[:top_k], start=1)]
        return ReponseRecherche(question=question, utilisateur=utilisateur.username, configuration=configuration,
                                resultats=resultats, canaux=canaux,
                                duree_ms=int((time.perf_counter() - debut) * 1000))

    # -- configurations « texte » et « texte_images » (livrable 2) ------------------------------------
    def _fusion(self, question: str, user: User, photo: bytes | None, configuration: str,
                top_k: int) -> tuple[list[tuple[Element, float, list[str]]], dict[str, int]]:
        settings = get_settings()
        n = settings.candidates_per_list
        filtre = self.index.build_filter(user.groups)  # filtre d'accès AVANT la recherche
        listes: dict[str, list[str]] = {}
        pool: dict[str, Element] = {}

        def ajouter(nom: str, hits: list[tuple[Element, float]]) -> None:
            if hits:
                listes[nom] = [el.element_id for el, _ in hits]
                for el, _ in hits:
                    pool.setdefault(el.element_id, el)

        vecteur = self.text_encoder.encode([question])[0].tolist()
        ajouter("texte", self.index.search(self.index.text_collection, vecteur, filtre, n))
        if configuration == "texte_images":
            try:
                clip = self.clip_encoder
                ajouter("visuel", self.index.search(self.index.image_collection,
                                                    clip.encode_texts([question])[0].tolist(), filtre, n))
                if photo:
                    ajouter("photo", self.index.search(self.index.image_collection,
                                                       clip.encode_image_bytes(photo).tolist(), filtre, n))
            except Exception as error:  # noqa: BLE001 - la recherche texte reste disponible
                log.warning("Recherche visuelle indisponible : %s", error)
        scores = reciprocal_rank_fusion(listes, settings.rrf_k)
        ordre = sorted(scores, key=scores.get, reverse=True)[: max(top_k, 10)]
        classement = [(pool[k], scores[k], [nom for nom, l in listes.items() if k in l]) for k in ordre]
        return classement, {nom: len(l) for nom, l in listes.items()}

    # -- configuration « avancée » (au-delà du livrable 2) ------------------------------------------------
    def _avancee(self, question: str, user: User, photo: bytes | None,
                 top_k: int) -> tuple[list[tuple[Element, float, list[str]]], dict[str, int]]:
        from .retriever import MultimodalRetriever

        retriever = MultimodalRetriever(self.index, self._text_encoder, self._clip_encoder, self._reranker)
        result = retriever.search(question, user, image=photo, top_k=max(top_k, 10))
        classement = [(ev.element, ev.rerank_score if ev.rerank_score is not None else ev.score, ev.channels)
                      for ev in result.evidence]
        return classement, result.channels


_MOTEUR: MoteurRecherche | None = None


def rechercher(question: str, utilisateur: User, photo: bytes | None = None,
               configuration: Configuration = "texte_images", top_k: int = 5) -> ReponseRecherche:
    """Fonction de recherche du livrable 2 (moteur partagé dans le processus)."""
    global _MOTEUR
    if _MOTEUR is None:
        _MOTEUR = MoteurRecherche()
    return _MOTEUR.rechercher(question, utilisateur, photo, configuration, top_k)
