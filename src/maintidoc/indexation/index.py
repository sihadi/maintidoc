"""Index vectoriel Qdrant : collection textuelle (BGE-M3) et collection visuelle (CLIP).

Le filtre d'accès par groupe est appliqué DANS la requête Qdrant (avant récupération),
puis revérifié à l'affichage (§9 « Contrôle documentaire »).
"""

from __future__ import annotations

import json
import logging
import re
import threading
import uuid
from functools import lru_cache
from typing import Any

from qdrant_client import QdrantClient, models

from ..config import get_settings
from ..schemas import Element

log = logging.getLogger(__name__)
_NAMESPACE = uuid.UUID("6f1c2d1e-5b7a-4e0b-9a51-6d1f0a7c9e21")


def _slug(model_name: str) -> str:
    return re.sub(r"[^a-z0-9]+", "_", model_name.split("/")[-1].lower()).strip("_")


def point_id(element_id: str) -> str:
    return str(uuid.uuid5(_NAMESPACE, element_id))


_client_lock = threading.Lock()


@lru_cache
def _create_client() -> QdrantClient:
    settings = get_settings()
    if settings.qdrant_url in ("", "local"):
        settings.qdrant_path.mkdir(parents=True, exist_ok=True)
        return QdrantClient(path=str(settings.qdrant_path))
    return QdrantClient(url=settings.qdrant_url, timeout=60)


def get_client() -> QdrantClient:
    """Client unique par processus (Qdrant embarqué verrouille son dossier : un seul client possible)."""
    with _client_lock:
        return _create_client()


get_client.cache_clear = _create_client.cache_clear  # type: ignore[attr-defined]


class VectorIndex:
    def __init__(self, client: QdrantClient | None = None) -> None:
        settings = get_settings()
        self.client = client or get_client()
        # Le nom physique inclut le modèle : changer de modèle d'embedding ne réutilise jamais
        # une collection de dimension différente (Qdrant embarqué ne la supprime pas fiablement sous Windows).
        self.text_collection = f"{settings.qdrant_collection_text}__{_slug(settings.text_embedding_model)}"
        self.image_collection = f"{settings.qdrant_collection_image}__{_slug(settings.clip_image_model)}"

    # -- administration ---------------------------------------------------------------
    def ensure_collections(self, text_dim: int, image_dim: int) -> None:
        for name, dim in ((self.text_collection, text_dim), (self.image_collection, image_dim)):
            if self.client.collection_exists(name):
                current = self.client.get_collection(name).config.params.vectors.size
                if current != dim:
                    raise RuntimeError(f"La collection {name} a des vecteurs de dimension {current} ≠ {dim} : "
                                       "supprimer data/qdrant puis réindexer.")
                continue
            self.client.create_collection(name, vectors_config=models.VectorParams(size=dim,
                                                                                    distance=models.Distance.COSINE))
            if get_settings().qdrant_url in ("", "local"):
                continue  # Qdrant embarqué : index de payload sans effet (filtres évalués en mémoire)
            for field in ("groupes", "document_id", "equipement_ids", "element_type", "usage_test"):
                self.client.create_payload_index(name, field, models.PayloadSchemaType.KEYWORD)
            if name == self.text_collection:
                self.client.create_payload_index(
                    name, "text", models.TextIndexParams(type=models.TextIndexType.TEXT, lowercase=True,
                                                         tokenizer=models.TokenizerType.WORD, min_token_len=2))

    def is_ready(self) -> bool:
        try:
            return (self.client.collection_exists(self.text_collection)
                    and (self.client.count(self.text_collection, exact=False).count or 0) > 0)
        except Exception:  # noqa: BLE001
            return False

    def counts(self) -> dict[str, int]:
        """Nombre de points par collection logique (maintidoc_text / maintidoc_image)."""
        settings = get_settings()
        out = {}
        for logical, name in ((settings.qdrant_collection_text, self.text_collection),
                              (settings.qdrant_collection_image, self.image_collection)):
            out[logical] = self.client.count(name).count if self.client.collection_exists(name) else 0
        return out

    def delete_document(self, document_id: str) -> None:
        selector = models.FilterSelector(filter=models.Filter(must=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id))]))
        for name in (self.text_collection, self.image_collection):
            if self.client.collection_exists(name):
                self.client.delete(name, points_selector=selector, wait=True)

    def upsert(self, collection: str, elements: list[Element], vectors: list[list[float]]) -> None:
        if not elements:
            return
        points = [models.PointStruct(id=point_id(el.element_id), vector=list(map(float, vec)), payload=el.payload())
                  for el, vec in zip(elements, vectors, strict=True)]
        self.client.upsert(collection, points=points, wait=True)

    # -- recherche ----------------------------------------------------------------------
    @staticmethod
    def build_filter(groups: list[str], equipment_ids: list[str] | None = None,
                     text_match: str | None = None, exclude_types: list[str] | None = None) -> models.Filter:
        """Filtre de charge utile appliqué DANS la requête Qdrant (contrôle d'accès avant recherche).

        Refus explicite si l'utilisateur n'a aucun groupe : un filtre vide ne doit jamais tout renvoyer.
        """
        if not groups:
            raise PermissionError("Aucun groupe d'accès : recherche refusée.")
        must: list[Any] = [models.FieldCondition(key="groupes", match=models.MatchAny(any=list(groups)))]
        if equipment_ids:
            must.append(models.FieldCondition(key="equipement_ids", match=models.MatchAny(any=list(equipment_ids))))
        if text_match:
            must.append(models.FieldCondition(key="text", match=models.MatchText(text=text_match)))
        must_not = [models.FieldCondition(key="element_type", match=models.MatchAny(any=exclude_types))] \
            if exclude_types else None
        return models.Filter(must=must, must_not=must_not)

    def search(self, collection: str, vector: list[float], flt: models.Filter, limit: int) -> list[tuple[Element, float]]:
        if not self.client.collection_exists(collection):
            return []
        hits = self.client.query_points(collection, query=list(map(float, vector)), query_filter=flt,
                                        limit=limit, with_payload=True).points
        return [(Element(**hit.payload), float(hit.score)) for hit in hits]

    def scroll_text(self, flt: models.Filter, limit: int) -> list[Element]:
        points, _ = self.client.scroll(self.text_collection, scroll_filter=flt, limit=limit, with_payload=True)
        return [Element(**p.payload) for p in points]

    def browse(self, groups: list[str], document_id: str | None = None, element_type: str | None = None,
               limit: int = 50, offset: str | None = None) -> tuple[list[Element], str | None]:
        """Parcours des chunks indexés (filtrés par groupes) pour l'inspection de l'index."""
        must: list[Any] = [models.FieldCondition(key="groupes", match=models.MatchAny(any=list(groups)))]
        if document_id:
            must.append(models.FieldCondition(key="document_id", match=models.MatchValue(value=document_id)))
        if element_type:
            must.append(models.FieldCondition(key="element_type", match=models.MatchValue(value=element_type)))
        if not self.client.collection_exists(self.text_collection):
            return [], None
        points, next_offset = self.client.scroll(self.text_collection, scroll_filter=models.Filter(must=must), limit=limit,
                                                 offset=offset, with_payload=True)
        return [Element(**p.payload) for p in points], (str(next_offset) if next_offset is not None else None)

    def get_element(self, element_id: str) -> Element | None:
        for name in (self.text_collection, self.image_collection):
            if not self.client.collection_exists(name):
                continue
            points = self.client.retrieve(name, ids=[point_id(element_id)], with_payload=True)
            if points:
                return Element(**points[0].payload)
        return None


def write_manifest(data: dict[str, Any]) -> None:
    path = get_settings().data_dir / "index_manifest.json"
    path.write_text(json.dumps(data, indent=2, ensure_ascii=False), encoding="utf-8")


def read_manifest() -> dict[str, Any]:
    path = get_settings().data_dir / "index_manifest.json"
    return json.loads(path.read_text(encoding="utf-8")) if path.exists() else {}
