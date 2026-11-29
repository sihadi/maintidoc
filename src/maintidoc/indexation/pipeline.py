"""Pipeline d'indexation : extraction → embeddings → Qdrant + métadonnées SQL + manifeste versionné."""

from __future__ import annotations

import hashlib
import io
import logging
import sys
import time
from collections.abc import Callable, Iterable
from datetime import UTC, datetime
from pathlib import Path

from PIL import Image

from ..config import get_settings
from ..ingestion.extractors import extract
from ..ingestion.inventory import Inventory, load_inventory
from ..ingestion.ocr import ocr_available
from ..schemas import VISUAL_TYPES, Element, ElementType
from ..storage import (
    clear_indexed,
    completed_documents,
    file_signature,
    get_asset_store,
    mark_indexed,
    save_document,
)
from .encoders import get_clip_encoder, get_text_encoder
from .index import VectorIndex, write_manifest

log = logging.getLogger(__name__)


def embedding_text(element: Element) -> str:
    """Texte encodé : en-tête de contexte (document, équipement, page) + contenu.

    L'en-tête aide à distinguer des passages similaires appartenant à des équipements différents.
    """
    where = f"p.{element.page}" if element.page else (f"t={int(element.start_s)}s" if element.start_s else "")
    header = " | ".join(filter(None, [element.title, ", ".join(element.equipement_ids), where]))
    return f"{header}\n{element.text}"


def index_version() -> str:
    settings = get_settings()
    signature = "|".join([settings.text_embedding_model, settings.clip_image_model, settings.clip_text_model,
                          str(settings.chunk_size), str(settings.chunk_overlap), load_inventory().fingerprint()])
    return hashlib.sha256(signature.encode()).hexdigest()[:12]


class Indexer:
    def __init__(self, index: VectorIndex | None = None, inventory: Inventory | None = None) -> None:
        self.index = index or VectorIndex()
        self.inventory = inventory or load_inventory()
        self.text_encoder = get_text_encoder()
        try:
            self.clip = get_clip_encoder()
        except Exception as error:  # noqa: BLE001 - index textuel seul, signalé dans le manifeste
            log.warning("Encodeur CLIP indisponible, index visuel ignoré : %s", error)
            self.clip = None
        self.index.ensure_collections(self.text_encoder.dim, self.clip.dim if self.clip else 512)

    def index_file(self, path: Path) -> dict[str, int]:
        """Indexe un fichier de façon atomique du point de vue de la reprise.

        Le marqueur de complétion est retiré au début et réécrit seulement à la fin : un fichier
        interrompu (veille prolongée, arrêt, plantage) n'est donc jamais considéré comme terminé.
        """
        meta = self.inventory.meta_for(path)
        clear_indexed(meta.document_id, self.index.text_collection)
        elements = list(extract(path, meta))
        self.index.delete_document(meta.document_id)

        textual = [el for el in elements if el.text.strip()]
        for start in range(0, len(textual), 64):
            batch = textual[start:start + 64]
            vectors = self.text_encoder.encode([embedding_text(el) for el in batch])
            self.index.upsert(self.index.text_collection, batch, [v.tolist() for v in vectors])

        visual = [el for el in elements if el.element_type in VISUAL_TYPES and el.asset_key] if self.clip else []
        store = get_asset_store()
        for start in range(0, len(visual), 32):
            batch = visual[start:start + 32]
            images = [Image.open(io.BytesIO(store.get(el.asset_key))) for el in batch]
            vectors = self.clip.encode_images(images)
            self.index.upsert(self.index.image_collection, batch, [v.tolist() for v in vectors])

        save_document(meta, elements)
        # Contrôle : le nombre de points écrits doit correspondre aux éléments produits.
        written, expected = self.count_points(meta.document_id), len({el.element_id for el in textual})
        if written != expected:
            raise RuntimeError(f"{meta.document_id} : {written} points textuels écrits pour {expected} attendus")
        if visual:
            written_v = self.count_points(meta.document_id, self.index.image_collection)
            expected_v = len({el.element_id for el in visual})
            if written_v != expected_v:
                raise RuntimeError(f"{meta.document_id} : {written_v} vecteurs visuels écrits pour {expected_v}")
        mark_indexed(meta.document_id, self.index.text_collection, file_signature(path), len(textual), len(visual))
        counts: dict[str, int] = {}
        for el in elements:
            counts[str(el.element_type)] = counts.get(str(el.element_type), 0) + 1
        return counts

    def count_points(self, document_id: str, collection: str | None = None) -> int:
        from qdrant_client import models

        flt = models.Filter(must=[models.FieldCondition(key="document_id",
                                                        match=models.MatchValue(value=document_id))])
        return self.index.client.count(collection or self.index.text_collection, count_filter=flt,
                                       exact=True).count

    def is_indexed(self, path: Path, completed: dict | None = None) -> bool:
        """Terminé = marqueur de complétion présent, même fichier (signature) et même modèle (collection)."""
        meta = self.inventory.meta_for(path)
        completed = completed if completed is not None else completed_documents(self.index.text_collection)
        row = completed.get(meta.document_id)
        return row is not None and row.file_signature == file_signature(path)

    def run(self, paths: Iterable[Path] | None = None,
            progress: Callable[[int, int, str], None] | None = None, resume: bool = False) -> dict:
        files = sorted(paths if paths is not None else self.inventory.iter_files(), key=priority)
        totals: dict[str, int] = {}
        errors: list[dict[str, str]] = []
        skipped = 0
        started = time.time()
        completed = completed_documents(self.index.text_collection) if resume else {}
        keep_awake(True)
        try:
            for i, path in enumerate(files, start=1):
                if resume and self.is_indexed(path, completed):
                    skipped += 1
                    if progress:
                        progress(i, len(files), f"{path.name} (déjà indexé, ignoré)")
                    continue
                if progress:
                    progress(i, len(files), path.name)
                self._index_one(path, totals, errors)
            # Une seconde tentative pour les fichiers en échec (erreur transitoire, reprise après veille…).
            failed, errors = [Path(e["file"]) for e in errors], []
            for path in failed:
                if progress:
                    progress(len(files), len(files), f"nouvelle tentative : {path.name}")
                self._index_one(path, totals, errors)
        finally:
            keep_awake(False)
        summary = {
            "index_version": index_version(),
            "indexed_at": datetime.now(UTC).isoformat(),
            "files": len(files),
            "skipped_already_indexed": skipped,
            "elements": totals,
            "errors": errors,
            "duration_s": round(time.time() - started, 1),
            "ocr_enabled": ocr_available(),
            "visual_index": self.clip is not None,
            "collections": self.index.counts(),
            "text_embedding_model": get_settings().text_embedding_model,
            "clip_models": [get_settings().clip_image_model, get_settings().clip_text_model],
        }
        write_manifest(summary)
        return summary

    def _index_one(self, path: Path, totals: dict[str, int], errors: list[dict[str, str]]) -> None:
        try:
            for key, value in self.index_file(path).items():
                totals[key] = totals.get(key, 0) + value
        except Exception as error:  # noqa: BLE001 - un fichier défectueux n'arrête pas l'indexation
            log.exception("Échec d'indexation : %s", path)
            errors.append({"file": str(path), "error": str(error)[:300]})


def priority(path: Path) -> tuple[int, str]:
    """Ordre d'indexation : manuels des équipements d'abord, documentation de contexte (docs_supp) en dernier."""
    posix = path.as_posix()
    order = [("documents/famille_1/", 0), ("documents/famille_2/", 1), ("images/", 2), ("videos/", 3),
             ("documents/docs_supp/", 4)]
    return next((rank for marker, rank in order if marker in posix), 5), posix


def keep_awake(active: bool) -> None:
    """Empêche la mise en veille de Windows pendant une indexation longue (sans effet ailleurs)."""
    if sys.platform != "win32":
        return
    import ctypes

    es_continuous, es_system_required = 0x80000000, 0x00000001
    ctypes.windll.kernel32.SetThreadExecutionState(es_continuous | (es_system_required if active else 0))


__all__ = ["Indexer", "embedding_text", "index_version", "ElementType"]
