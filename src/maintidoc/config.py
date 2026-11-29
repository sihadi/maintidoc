"""Configuration centralisée (variables d'environnement / fichier .env).

Aucun secret n'a de valeur par défaut exploitable en production : les secrets de
développement sont signalés au démarrage par ``Settings.insecure_defaults``.
"""

from __future__ import annotations

from functools import lru_cache
from pathlib import Path

from pydantic_settings import BaseSettings, SettingsConfigDict

PROJECT_ROOT = Path(__file__).resolve().parents[2]
_DEV_SECRET = "dev-only-change-me"


class Settings(BaseSettings):
    model_config = SettingsConfigDict(
        env_file=PROJECT_ROOT / ".env", env_prefix="MAINTIDOC_", case_sensitive=False, extra="ignore"
    )

    # --- Chemins -----------------------------------------------------------------
    corpus_dir: Path = PROJECT_ROOT / "corpus"
    inventory_file: Path = PROJECT_ROOT / "corpus" / "inventaire.csv"
    data_dir: Path = PROJECT_ROOT / "data"
    prompts_dir: Path = PROJECT_ROOT / "prompts"
    users_file: Path = PROJECT_ROOT / "config" / "utilisateurs.yaml"

    # --- Stockage ---------------------------------------------------------------------
    # "local" => Qdrant embarqué dans data/qdrant (aucun service requis) ; sinon URL http.
    qdrant_url: str = "local"
    qdrant_dir: Path | None = None  # dossier de l'index Qdrant embarqué (défaut : data/qdrant)
    qdrant_collection_text: str = "maintidoc_text"
    qdrant_collection_image: str = "maintidoc_image"
    database_url: str = ""  # vide => sqlite:///data/maintidoc.db ; Postgres en Docker
    asset_backend: str = "local"  # local | minio
    minio_endpoint: str = "localhost:9000"
    minio_access_key: str = ""
    minio_secret_key: str = ""
    minio_bucket: str = "maintidoc-assets"
    minio_secure: bool = False

    # --- Modèles ------------------------------------------------------------------------
    text_embedding_model: str = "BAAI/bge-m3"
    clip_image_model: str = "sentence-transformers/clip-ViT-B-32"
    clip_text_model: str = "sentence-transformers/clip-ViT-B-32-multilingual-v1"
    reranker_model: str = "cross-encoder/mmarco-mMiniLMv2-L12-H384-v1"
    reranker_adapted_path: str = ""  # chemin du reranker affiné (vide => modèle d'origine)
    reranker_mode: str = "base"  # none | base | adapted
    device: str = "cpu"

    # VLM : ollama (local, poids ouverts) | openai (vLLM sur Colab/Kaggle) | transformers | extractive
    vlm_backend: str = "ollama"
    ollama_base_url: str = "http://localhost:11434"
    ollama_model: str = "qwen2.5vl:7b"
    openai_base_url: str = ""
    openai_api_key: str = ""
    openai_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    transformers_model: str = "Qwen/Qwen2.5-VL-7B-Instruct"
    vlm_timeout_s: float = 240.0
    vlm_temperature: float = 0.1

    # --- Ingestion ----------------------------------------------------------------------
    chunk_size: int = 1000
    chunk_overlap: int = 150
    ocr_languages: str = "fra+eng"
    min_figure_side: int = 160
    max_figures_per_page: int = 16
    extract_tables: bool = True
    video_frame_interval_s: float = 12.0
    video_max_frames: int = 40
    transcribe_videos: bool = True
    whisper_model: str = "small"

    # --- Recherche ----------------------------------------------------------------------
    candidates_per_list: int = 30
    rrf_k: int = 60
    top_k: int = 6

    # --- Sécurité -----------------------------------------------------------------------
    auth_secret: str = _DEV_SECRET
    approval_secret: str = _DEV_SECRET
    token_ttl_s: int = 8 * 3600
    approval_ttl_s: int = 15 * 60
    requests_per_minute: int = 12

    # --- Budgets du prototype (§9) ------------------------------------------------------------
    max_mcp_calls: int = 3
    max_model_calls: int = 6
    max_processing_s: float = 60.0
    max_image_bytes: int = 8 * 1024 * 1024
    max_image_side: int = 1280
    max_context_chars: int = 12000
    max_new_tokens: int = 700

    # --- MCP / suivi ----------------------------------------------------------------------
    mcp_server_url: str = ""  # vide => serveur MCP en processus ; sinon http://host:8765/mcp
    mlflow_tracking_uri: str = ""  # vide => suivi local data/runs.jsonl uniquement

    @property
    def qdrant_path(self) -> Path:
        return self.qdrant_dir or self.data_dir / "qdrant"

    @property
    def assets_dir(self) -> Path:
        return self.data_dir / "assets"

    @property
    def resolved_database_url(self) -> str:
        return self.database_url or f"sqlite:///{(self.data_dir / 'maintidoc.db').as_posix()}"

    @property
    def maintenance_db(self) -> Path:
        return self.data_dir / "maintenance.db"

    @property
    def insecure_defaults(self) -> list[str]:
        return [name for name in ("auth_secret", "approval_secret") if getattr(self, name) == _DEV_SECRET]


@lru_cache
def get_settings() -> Settings:
    settings = Settings()
    settings.data_dir.mkdir(parents=True, exist_ok=True)
    return settings


def reset_settings_cache() -> None:
    get_settings.cache_clear()
