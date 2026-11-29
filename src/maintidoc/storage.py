"""Stockage : fichiers dérivés (local ou MinIO) et métadonnées relationnelles (SQLite ou PostgreSQL).

Les connexions sont paresseuses : importer ce module ne contacte aucun service.
"""

from __future__ import annotations

import io
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path
from typing import Any, Protocol

from sqlalchemy import JSON, DateTime, Integer, String, Text, create_engine, delete, select
from sqlalchemy.engine import Engine
from sqlalchemy.orm import DeclarativeBase, Mapped, Session, mapped_column

from .config import get_settings

# --------------------------------------------------------------------------------------
# Fichiers dérivés (figures, pages rendues, trames vidéo)
# --------------------------------------------------------------------------------------


class AssetStore(Protocol):
    def put(self, key: str, data: bytes) -> str: ...
    def get(self, key: str) -> bytes: ...
    def exists(self, key: str) -> bool: ...


class LocalAssetStore:
    def __init__(self, root: Path) -> None:
        self.root = root
        root.mkdir(parents=True, exist_ok=True)

    def _path(self, key: str) -> Path:
        path = (self.root / key).resolve()
        if self.root.resolve() not in path.parents:
            raise ValueError("Clé d'asset invalide")
        return path

    def put(self, key: str, data: bytes) -> str:
        path = self._path(key)
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_bytes(data)
        return key

    def get(self, key: str) -> bytes:
        return self._path(key).read_bytes()

    def exists(self, key: str) -> bool:
        return self._path(key).exists()


class MinioAssetStore:
    def __init__(self) -> None:
        from minio import Minio

        settings = get_settings()
        self.bucket = settings.minio_bucket
        self.client = Minio(settings.minio_endpoint, access_key=settings.minio_access_key,
                            secret_key=settings.minio_secret_key, secure=settings.minio_secure)
        if not self.client.bucket_exists(self.bucket):
            self.client.make_bucket(self.bucket)

    def put(self, key: str, data: bytes) -> str:
        self.client.put_object(self.bucket, key, io.BytesIO(data), length=len(data))
        return key

    def get(self, key: str) -> bytes:
        response = self.client.get_object(self.bucket, key)
        try:
            return response.read()
        finally:
            response.close()
            response.release_conn()

    def exists(self, key: str) -> bool:
        try:
            self.client.stat_object(self.bucket, key)
            return True
        except Exception:  # noqa: BLE001
            return False


@lru_cache
def get_asset_store() -> AssetStore:
    settings = get_settings()
    if settings.asset_backend == "minio":
        return MinioAssetStore()
    return LocalAssetStore(settings.assets_dir)


# --------------------------------------------------------------------------------------
# Métadonnées relationnelles
# --------------------------------------------------------------------------------------


class Base(DeclarativeBase):
    pass


class DocumentRow(Base):
    __tablename__ = "documents"
    document_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    fichier: Mapped[str] = mapped_column(Text)
    titre: Mapped[str] = mapped_column(Text, default="")
    version: Mapped[str] = mapped_column(String(120), default="")
    famille: Mapped[str] = mapped_column(String(60), default="")
    groupes: Mapped[list[str]] = mapped_column(JSON, default=list)
    equipement_ids: Mapped[list[str]] = mapped_column(JSON, default=list)
    usage_test: Mapped[str] = mapped_column(String(40), default="normal")
    elements: Mapped[int] = mapped_column(Integer, default=0)
    indexed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


class ElementRow(Base):
    __tablename__ = "elements"
    element_id: Mapped[str] = mapped_column(String(220), primary_key=True)
    document_id: Mapped[str] = mapped_column(String(160), index=True)
    element_type: Mapped[str] = mapped_column(String(20))
    page: Mapped[int | None] = mapped_column(Integer, nullable=True)
    asset_key: Mapped[str | None] = mapped_column(Text, nullable=True)
    extra: Mapped[dict[str, Any]] = mapped_column(JSON, default=dict)


class IndexStatusRow(Base):
    """Marqueur de complétion : écrit UNIQUEMENT après que tous les chunks d'un fichier sont dans l'index.

    Clé (document, collection) : un changement de modèle d'embedding repart de zéro ;
    ``file_signature`` (taille + date) : un fichier modifié est réindexé.
    """

    __tablename__ = "index_status"
    document_id: Mapped[str] = mapped_column(String(160), primary_key=True)
    collection: Mapped[str] = mapped_column(String(160), primary_key=True)
    file_signature: Mapped[str] = mapped_column(String(80))
    text_points: Mapped[int] = mapped_column(Integer, default=0)
    visual_points: Mapped[int] = mapped_column(Integer, default=0)
    completed_at: Mapped[datetime] = mapped_column(DateTime(timezone=True), default=lambda: datetime.now(UTC))


def file_signature(path: Path) -> str:
    stat = path.stat()
    return f"{stat.st_size}:{int(stat.st_mtime)}"


def mark_indexed(document_id: str, collection: str, signature: str, text_points: int, visual_points: int) -> None:
    with Session(get_engine()) as session, session.begin():
        session.merge(IndexStatusRow(document_id=document_id, collection=collection, file_signature=signature,
                                     text_points=text_points, visual_points=visual_points,
                                     completed_at=datetime.now(UTC)))


def clear_indexed(document_id: str, collection: str) -> None:
    with Session(get_engine()) as session, session.begin():
        session.execute(delete(IndexStatusRow).where(IndexStatusRow.document_id == document_id,
                                                     IndexStatusRow.collection == collection))


def completed_documents(collection: str) -> dict[str, IndexStatusRow]:
    with Session(get_engine()) as session:
        rows = session.scalars(select(IndexStatusRow).where(IndexStatusRow.collection == collection))
        return {row.document_id: row for row in rows}


@lru_cache
def get_engine() -> Engine:
    engine = create_engine(get_settings().resolved_database_url, pool_pre_ping=True)
    Base.metadata.create_all(engine)
    return engine


def save_document(meta: Any, elements: list[Any]) -> None:
    with Session(get_engine()) as session, session.begin():
        session.execute(delete(ElementRow).where(ElementRow.document_id == meta.document_id))
        session.merge(DocumentRow(
            document_id=meta.document_id, fichier=meta.fichier, titre=meta.titre, version=meta.version,
            famille=meta.famille_equipement, groupes=meta.groupes, equipement_ids=meta.equipement_ids,
            usage_test=meta.usage_test, elements=len(elements), indexed_at=datetime.now(UTC),
        ))
        for el in elements:
            session.add(ElementRow(element_id=el.element_id, document_id=el.document_id,
                                   element_type=str(el.element_type), page=el.page, asset_key=el.asset_key,
                                   extra={"start_s": el.start_s, "end_s": el.end_s}))


def get_document_row(document_id: str) -> DocumentRow | None:
    with Session(get_engine()) as session:
        return session.get(DocumentRow, document_id)


def get_element_row(element_id: str) -> ElementRow | None:
    with Session(get_engine()) as session:
        return session.get(ElementRow, element_id)


def indexed_document_ids() -> set[str]:
    with Session(get_engine()) as session:
        return set(session.scalars(select(DocumentRow.document_id)))
