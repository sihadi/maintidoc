"""API FastAPI : authentification, autorisation, requêtes multimodales, approbation, accès aux sources."""

from __future__ import annotations

import logging
import threading
from contextlib import asynccontextmanager
from typing import Annotated, Literal

from fastapi import Depends, FastAPI, File, Form, HTTPException, Query, Response, UploadFile, status
from fastapi.security import HTTPAuthorizationCredentials, HTTPBearer
from pydantic import BaseModel

from ..config import get_settings
from ..schemas import AssistantResponse, TicketDraft, User
from ..security import RateLimiter, authenticate, can_access_groups, issue_user_token, user_from_token

log = logging.getLogger("maintidoc.api")
_bearer = HTTPBearer(auto_error=False)
_state: dict = {"service": None, "index_job": {"running": False, "last": None, "progress": None}}


def get_service():
    if _state["service"] is None:
        from ..agent.service import MaintiDocService

        _state["service"] = MaintiDocService()
    return _state["service"]


@asynccontextmanager
async def lifespan(_: FastAPI):
    settings = get_settings()
    for name in settings.insecure_defaults:
        log.warning("Secret de développement utilisé pour %s : définir MAINTIDOC_%s en production.",
                    name, name.upper())
    yield


app = FastAPI(title="MAINTiDOC API", version="0.2.0", lifespan=lifespan,
              description="Assistant documentaire multimodal pour la maintenance (données fictives).")
_limiter = RateLimiter(get_settings().requests_per_minute)


def current_user(credentials: Annotated[HTTPAuthorizationCredentials | None, Depends(_bearer)]) -> User:
    user = user_from_token(credentials.credentials) if credentials else None
    if user is None:
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Authentification requise.",
                            headers={"WWW-Authenticate": "Bearer"})
    return user


UserDep = Annotated[User, Depends(current_user)]


class LoginRequest(BaseModel):
    username: str
    password: str


class DecisionRequest(BaseModel):
    action: Literal["approve", "edit", "reject"]
    draft: TicketDraft | None = None


@app.post("/auth/login")
def login(body: LoginRequest) -> dict:
    user = authenticate(body.username, body.password)
    if user is None:
        log.info("auth_refusee")
        raise HTTPException(status.HTTP_401_UNAUTHORIZED, "Identifiants invalides.")
    return {"access_token": issue_user_token(user), "token_type": "bearer", "user": user.model_dump()}


@app.get("/health")
def health() -> dict:
    return {"status": "ok"}


@app.get("/status")
def service_status(user: UserDep) -> dict:
    from ..indexation.index import VectorIndex, read_manifest

    settings = get_settings()
    vlm = get_service().vlm.name if _state["service"] else f"{settings.vlm_backend} (non chargé)"
    index = VectorIndex()
    storage = {
        "chunks_vectoriels": (f"Qdrant embarqué : {settings.qdrant_path}" if settings.qdrant_url in ("", "local")
                              else f"Qdrant serveur : {settings.qdrant_url}"),
        "collections": index.counts(),
        "collections_qdrant": [index.text_collection, index.image_collection],
        "metadonnees_sql": settings.resolved_database_url.split("@")[-1],
        "images_derivees": (str(settings.assets_dir) if settings.asset_backend == "local"
                            else f"MinIO bucket {settings.minio_bucket}"),
        "manifeste_index": str(settings.data_dir / "index_manifest.json"),
        "historique_mcp": str(settings.maintenance_db),
        "journal_executions": str(settings.data_dir / "runs.jsonl"),
    }
    return {"index_ready": index.is_ready(), "manifest": read_manifest(), "vlm": vlm,
            "text_embedding_model": settings.text_embedding_model, "reranker_mode": settings.reranker_mode,
            "index_job": _state["index_job"], "user": user.username, "storage": storage}


@app.get("/chunks")
def list_chunks(user: UserDep, document_id: str | None = None, element_type: str | None = None,
                limit: int = 50, offset: str | None = None) -> dict:
    """Inspection des chunks indexés, limitée aux groupes de l'utilisateur."""
    from ..indexation.index import VectorIndex

    elements, next_offset = VectorIndex().browse(user.groups, document_id, element_type, min(limit, 200), offset)
    return {"count": len(elements), "next_offset": next_offset,
            "chunks": [e.model_dump(include={"element_id", "document_id", "element_type", "page", "start_s", "lang",
                                             "title", "version", "equipement_ids", "groupes", "usage_test",
                                             "asset_key", "text"}) for e in elements]}


@app.post("/ask", response_model=AssistantResponse)
def ask(user: UserDep, question: Annotated[str, Form(min_length=3, max_length=2000)],
        image: Annotated[UploadFile | None, File()] = None) -> AssistantResponse:
    if not _limiter.allow(user.username):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Quota de requêtes atteint, réessayez dans une minute.")
    data = None
    if image is not None and image.filename:
        if image.content_type not in {"image/jpeg", "image/png", "image/webp"}:
            raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Formats acceptés : JPEG, PNG, WebP.")
        data = image.file.read(get_settings().max_image_bytes + 1)
    from ..indexation.index import VectorIndex

    if not VectorIndex().is_ready():
        raise HTTPException(status.HTTP_409_CONFLICT, "Le corpus n'est pas indexé (POST /index par un responsable).")
    log.info("ask user=%s has_image=%s len=%d", user.username, bool(data), len(question))  # aucun contenu brut
    return get_service().ask(user, question, data)


def _read_photo(photo: UploadFile | None) -> bytes | None:
    if photo is None or not photo.filename:
        return None
    if photo.content_type not in {"image/jpeg", "image/png", "image/webp"}:
        raise HTTPException(status.HTTP_415_UNSUPPORTED_MEDIA_TYPE, "Formats acceptés : JPEG, PNG, WebP.")
    limit = get_settings().max_image_bytes
    data = photo.file.read(limit + 1)
    if len(data) > limit:
        raise HTTPException(status.HTTP_413_REQUEST_ENTITY_TOO_LARGE, "Image trop volumineuse.")
    return data


@app.post("/search")
def search(user: UserDep, question: Annotated[str, Form(min_length=3, max_length=2000)],
           photo: Annotated[UploadFile | None, File()] = None,
           configuration: Annotated[Literal["texte", "texte_images", "avancee"], Form()] = "texte_images",
           top_k: Annotated[int, Form(ge=1, le=20)] = 5) -> dict:
    """Recherche multimodale du livrable 2 : top k éléments sourcés, sans génération.

    Le filtre de groupes de l'utilisateur est appliqué dans la requête Qdrant (avant la recherche).
    """
    if not _limiter.allow(user.username):
        raise HTTPException(status.HTTP_429_TOO_MANY_REQUESTS, "Quota de requêtes atteint, réessayez dans une minute.")
    data = _read_photo(photo)
    from ..recherche.recherche import rechercher

    log.info("search user=%s config=%s has_photo=%s", user.username, configuration, bool(data))
    return rechercher(question, user, data, configuration, top_k).to_dict()


@app.get("/documents/{document_id}/pages/{page}")
def document_page(document_id: str, page: int, user: UserDep) -> Response:
    """Rendu PNG d'une page d'un PDF : refusé (403) si le document n'appartient pas aux groupes de l'utilisateur."""
    import pymupdf

    from ..ingestion.inventory import load_inventory

    meta = load_inventory().by_id.get(document_id)
    if meta is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document introuvable.")
    if not can_access_groups(user, meta.groupes):
        log.info("acces_refuse user=%s document=%s page=%d", user.username, document_id, page)
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Accès refusé à ce document.")
    path = (get_settings().corpus_dir / meta.fichier).resolve()
    if path.suffix.lower() != ".pdf":
        raise HTTPException(status.HTTP_400_BAD_REQUEST, "Ce document n'est pas un PDF.")
    with pymupdf.open(path) as doc:
        if not 1 <= page <= doc.page_count:
            raise HTTPException(status.HTTP_404_NOT_FOUND, "Page inexistante.")
        return Response(doc[page - 1].get_pixmap(dpi=110).tobytes("png"), media_type="image/png")


@app.post("/tickets/{thread_id}/decision", response_model=AssistantResponse)
def ticket_decision(thread_id: str, body: DecisionRequest, user: UserDep) -> AssistantResponse:
    from ..agent.service import ThreadAccessError

    try:
        return get_service().decide(user, thread_id, body.action, body.draft)
    except ThreadAccessError as error:
        raise HTTPException(status.HTTP_403_FORBIDDEN, str(error)) from error
    except ValueError as error:
        raise HTTPException(status.HTTP_409_CONFLICT, str(error)) from error


@app.get("/elements/{element_id:path}/image")
def element_image(element_id: str, user: UserDep) -> Response:
    """Image d'une figure / page / trame citée : contrôle d'accès revérifié à l'affichage."""
    from ..indexation.index import VectorIndex
    from ..storage import get_asset_store

    element = VectorIndex().get_element(element_id)
    if element is None or not element.asset_key:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Élément introuvable.")
    if not can_access_groups(user, element.groupes):
        log.info("acces_refuse user=%s element=%s", user.username, element_id)
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Accès refusé à cet élément.")
    return Response(get_asset_store().get(element.asset_key), media_type="image/png")


@app.get("/documents/{document_id}")
def document_file(document_id: str, user: UserDep) -> Response:
    """Ouverture du document source, avec le même contrôle d'accès que la recherche."""
    from ..ingestion.inventory import load_inventory

    meta = load_inventory().by_id.get(document_id)
    if meta is None:
        raise HTTPException(status.HTTP_404_NOT_FOUND, "Document introuvable.")
    if not can_access_groups(user, meta.groupes):
        log.info("acces_refuse user=%s document=%s", user.username, document_id)
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Accès refusé à ce document.")
    path = (get_settings().corpus_dir / meta.fichier).resolve()
    media = {".pdf": "application/pdf", ".png": "image/png", ".jpg": "image/jpeg", ".jpeg": "image/jpeg",
             ".mp4": "video/mp4"}.get(path.suffix.lower(), "application/octet-stream")
    return Response(path.read_bytes(), media_type=media)


@app.post("/index", status_code=status.HTTP_202_ACCEPTED)
def start_index(user: UserDep, only: Annotated[list[str] | None, Query()] = None) -> dict:
    """Indexation en tâche de fond ; ``only`` = sous-chaînes de chemin pour une indexation partielle."""
    if user.role != "responsable":
        raise HTTPException(status.HTTP_403_FORBIDDEN, "Indexation réservée aux responsables.")
    job = _state["index_job"]
    if job["running"]:
        raise HTTPException(status.HTTP_409_CONFLICT, "Une indexation est déjà en cours.")

    def run() -> None:
        from ..indexation.pipeline import Indexer
        from ..tracking import log_run

        try:
            indexer = Indexer()
            files = indexer.inventory.iter_files()
            if only:
                files = [f for f in files if any(token.lower() in f.as_posix().lower() for token in only)]
            summary = indexer.run(files, progress=lambda i, n, name: job.update(progress=f"{i}/{n} {name}"))
            job["last"] = {k: summary[k] for k in ("index_version", "files", "elements", "duration_s")} | {
                "errors": len(summary["errors"])}
            log_run("index", metrics={"files": summary["files"], "duration_s": summary["duration_s"],
                                      "errors": len(summary["errors"])}, user=user.username)
        except Exception as error:  # noqa: BLE001
            log.exception("Indexation échouée")
            job["last"] = {"error": str(error)[:300]}
        finally:
            job["running"] = False

    job.update(running=True, progress="chargement des modèles", last=None)  # avant le thread : pas de course
    threading.Thread(target=run, daemon=True).start()
    return {"status": "started"}
