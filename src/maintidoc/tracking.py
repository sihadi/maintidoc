"""Suivi des exécutions : versions (modèle, prompts, reranker, index) et métriques techniques.

Journalisation de MÉTADONNÉES uniquement (§9) : ni question, ni réponse, ni image brutes.
Toujours écrit dans data/runs.jsonl ; envoyé aussi à MLflow si MAINTIDOC_MLFLOW_TRACKING_URI est défini.
"""

from __future__ import annotations

import hashlib
import json
import logging
import threading
from datetime import UTC, datetime
from typing import Any

from .config import get_settings

log = logging.getLogger(__name__)
_lock = threading.Lock()


def run_versions() -> dict[str, str]:
    from .generation.prompts import prompt_versions
    from .indexation.index import read_manifest

    settings = get_settings()
    reranker = {"none": "none", "base": settings.reranker_model,
                "adapted": settings.reranker_adapted_path}.get(settings.reranker_mode, settings.reranker_mode)
    model = {"ollama": f"ollama:{settings.ollama_model}", "openai": f"openai:{settings.openai_model}",
             "transformers": settings.transformers_model}.get(settings.vlm_backend, settings.vlm_backend)
    return {"vlm": model, "reranker": reranker, "index_version": read_manifest().get("index_version", "absent"),
            **{f"prompt_{k}": v for k, v in prompt_versions().items()}}


def log_run(kind: str, metrics: dict[str, Any], params: dict[str, Any] | None = None,
            user: str | None = None) -> None:
    settings = get_settings()
    record = {
        "at": datetime.now(UTC).isoformat(), "kind": kind,
        "user_hash": hashlib.sha256(user.encode()).hexdigest()[:12] if user else None,
        "params": {**run_versions(), **(params or {})}, "metrics": metrics,
    }
    with _lock, (settings.data_dir / "runs.jsonl").open("a", encoding="utf-8") as handle:
        handle.write(json.dumps(record, ensure_ascii=False) + "\n")
    if not settings.mlflow_tracking_uri:
        return
    try:
        import mlflow

        mlflow.set_tracking_uri(settings.mlflow_tracking_uri)
        mlflow.set_experiment(f"maintidoc-{kind}")
        with mlflow.start_run(run_name=kind):
            mlflow.log_params({k: str(v)[:250] for k, v in record["params"].items()})
            mlflow.log_metrics({k: float(v) for k, v in metrics.items() if isinstance(v, (int, float))})
    except Exception as error:  # noqa: BLE001 - le suivi ne doit jamais casser une réponse
        log.warning("MLflow indisponible : %s", error)
