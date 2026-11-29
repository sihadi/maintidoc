"""Fixtures communes : répertoire de données temporaire, encodeurs et VLM factices (aucun téléchargement)."""

from __future__ import annotations

import hashlib
import json
import re

import numpy as np
import pytest


@pytest.fixture(autouse=True)
def isolated_settings(tmp_path, monkeypatch):
    monkeypatch.setenv("MAINTIDOC_DATA_DIR", str(tmp_path / "data"))
    monkeypatch.setenv("MAINTIDOC_QDRANT_URL", "local")
    monkeypatch.setenv("MAINTIDOC_VLM_BACKEND", "extractive")
    monkeypatch.setenv("MAINTIDOC_MCP_SERVER_URL", "")
    monkeypatch.setenv("MAINTIDOC_MLFLOW_TRACKING_URI", "")
    monkeypatch.setenv("MAINTIDOC_AUTH_SECRET", "test-auth-secret")
    monkeypatch.setenv("MAINTIDOC_APPROVAL_SECRET", "test-approval-secret")
    from maintidoc import config, storage
    from maintidoc.indexation import index
    from maintidoc.mcp_server import server

    caches = [config.get_settings, storage.get_asset_store, storage.get_engine, index.get_client, server.get_store]
    for cache in caches:
        cache.cache_clear()
    yield
    try:
        index.get_client().close()
    except Exception:  # noqa: BLE001
        pass
    for cache in caches:
        cache.cache_clear()


_TOKEN = re.compile(r"[a-zà-ÿ0-9]+", re.IGNORECASE)


class FakeTextEncoder:
    """Sac de mots haché (dimension 128) : suffisant pour des tests de recherche déterministes."""

    name = "fake-text"
    dim = 128

    def encode(self, texts, batch_size: int = 16):
        out = np.zeros((len(texts), self.dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for token in _TOKEN.findall(text.lower()):
                out[i, int(hashlib.md5(token.encode()).hexdigest(), 16) % self.dim] += 1
            norm = np.linalg.norm(out[i]) or 1.0
            out[i] /= norm
        return out


class FakeClip:
    name = "fake-clip"
    dim = 16

    def _vec(self, seed: str):
        rng = np.random.default_rng(int(hashlib.md5(seed.encode()).hexdigest(), 16) % 2**32)
        v = rng.normal(size=self.dim).astype(np.float32)
        return v / np.linalg.norm(v)

    def encode_texts(self, texts):
        return np.stack([self._vec(t) for t in texts])

    def encode_images(self, images):
        return np.stack([self._vec(str(im.size)) for im in images])

    def encode_image_bytes(self, data):
        return self._vec(str(len(data)))


class ScriptedVLM:
    """VLM factice : renvoie des réponses JSON scriptées par nom de schéma."""

    name = "scripted-vlm"

    def __init__(self, responses: dict[str, object] | None = None) -> None:
        self.responses = responses or {}
        self.calls: list[str] = []

    def complete(self, system, user, images=None, schema=None):
        name = schema.__name__ if schema else "text"
        self.calls.append(name)
        value = self.responses.get(name)
        if callable(value):
            value = value(user)
        if value is None:
            from maintidoc.generation.vlm import ExtractiveFallback

            return ExtractiveFallback().complete(system, user, images, schema)
        return value if isinstance(value, str) else json.dumps(value)


@pytest.fixture
def fake_text_encoder():
    return FakeTextEncoder()


@pytest.fixture
def fake_clip():
    return FakeClip()
