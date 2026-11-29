"""Encodeurs chargés à la demande : BGE-M3 (texte), CLIP multilingue (texte↔image), reranker."""

from __future__ import annotations

import io
import logging
import threading
from functools import lru_cache
from pathlib import Path

import numpy as np
from PIL import Image

from ..config import get_settings

log = logging.getLogger(__name__)
_lock = threading.Lock()


class TextEncoder:
    """BGE-M3 dense, multilingue : une question en français retrouve un manuel anglais."""

    def __init__(self, model_name: str) -> None:
        from sentence_transformers import SentenceTransformer

        self.name = model_name
        self.model = SentenceTransformer(model_name, device=get_settings().device)
        self.model.max_seq_length = 512
        self.dim = int(self.model.get_sentence_embedding_dimension() or 1024)

    def encode(self, texts: list[str], batch_size: int = 16) -> np.ndarray:
        return self.model.encode(texts, batch_size=batch_size, normalize_embeddings=True, show_progress_bar=False)


class ClipEncoder:
    """Espace commun texte-image : encodeur image CLIP + encodeur texte multilingue aligné."""

    def __init__(self, image_model: str, text_model: str) -> None:
        from sentence_transformers import SentenceTransformer

        device = get_settings().device
        self.name = f"{image_model}|{text_model}"
        self.image_model = SentenceTransformer(image_model, device=device)
        self.text_model = SentenceTransformer(text_model, device=device)
        self.dim = 512

    def encode_images(self, images: list[Image.Image]) -> np.ndarray:
        return self.image_model.encode([im.convert("RGB") for im in images], batch_size=16,
                                       normalize_embeddings=True, show_progress_bar=False)

    def encode_image_bytes(self, data: bytes) -> np.ndarray:
        return self.encode_images([Image.open(io.BytesIO(data))])[0]

    def encode_texts(self, texts: list[str]) -> np.ndarray:
        return self.text_model.encode(texts, normalize_embeddings=True, show_progress_bar=False)


class Reranker:
    def __init__(self, model_name_or_path: str) -> None:
        from sentence_transformers import CrossEncoder

        self.name = model_name_or_path
        self.model = CrossEncoder(model_name_or_path, device=get_settings().device, max_length=512)

    def score(self, query: str, passages: list[str]) -> list[float]:
        if not passages:
            return []
        return [float(s) for s in self.model.predict([(query, p) for p in passages], batch_size=16,
                                                      show_progress_bar=False)]


@lru_cache
def get_text_encoder() -> TextEncoder:
    with _lock:
        return TextEncoder(get_settings().text_embedding_model)


@lru_cache
def get_clip_encoder() -> ClipEncoder:
    with _lock:
        settings = get_settings()
        return ClipEncoder(settings.clip_image_model, settings.clip_text_model)


@lru_cache
def get_reranker(mode: str | None = None) -> Reranker | None:
    settings = get_settings()
    mode = mode or settings.reranker_mode
    if mode == "none":
        return None
    if mode == "adapted":
        path = settings.reranker_adapted_path
        if not path or not Path(path).exists():
            raise FileNotFoundError("MAINTIDOC_RERANKER_ADAPTED_PATH ne pointe vers aucun modèle affiné.")
        return Reranker(path)
    return Reranker(settings.reranker_model)
