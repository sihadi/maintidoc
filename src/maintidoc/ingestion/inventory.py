"""Lecture de l'inventaire du corpus : source des métadonnées et des groupes d'accès."""

from __future__ import annotations

import csv
import hashlib
import logging
import re
import unicodedata
from pathlib import Path

from ..config import get_settings
from ..schemas import DocumentMeta

log = logging.getLogger(__name__)

SUPPORTED_SUFFIXES = {".pdf", ".jpg", ".jpeg", ".png", ".webp", ".mp4", ".mov", ".webm", ".mkv", ".avi"}
_DEFAULT_GROUPS = {
    "famille_1": ["techniciens_ventilation", "responsables"],
    "famille_2": ["techniciens_monitoring", "responsables"],
}
_LANG_ALIASES = {"fr": "fr", "fre": "fr", "en": "en", "eng": "en", "es": "es", "espn": "es", "de": "de", "german": "de"}


def _split(value: str) -> list[str]:
    return [part.strip() for part in re.split(r"[;,]", value or "") if part.strip()]


def slugify(value: str) -> str:
    value = unicodedata.normalize("NFKD", value).encode("ascii", "ignore").decode()
    return re.sub(r"[^a-z0-9]+", "_", value.lower()).strip("_")[:80]


def _normalize_lang(value: str, path: str) -> str:
    value = (value or "").strip().lower()
    if value in _LANG_ALIASES:
        return _LANG_ALIASES[value]
    for part in reversed(Path(path).parts[:-1]):
        if part.lower() in _LANG_ALIASES:
            return _LANG_ALIASES[part.lower()]
    return ""


class Inventory:
    """Index des documents par chemin relatif au dossier corpus."""

    def __init__(self, corpus_dir: Path, inventory_file: Path) -> None:
        self.corpus_dir = corpus_dir
        self.by_path: dict[str, DocumentMeta] = {}
        self.by_id: dict[str, DocumentMeta] = {}
        if inventory_file.exists():
            with inventory_file.open(encoding="utf-8-sig", newline="") as handle:
                for row in csv.DictReader(handle):
                    meta = DocumentMeta(
                        document_id=row["document_id"].strip(),
                        fichier=row["fichier"].strip().replace("\\", "/"),
                        titre=row.get("titre", ""),
                        famille_equipement=row.get("famille_equipement", ""),
                        equipement_ids=_split(row.get("equipement_id", "")),
                        type_document=row.get("type_document", ""),
                        version=row.get("version", ""),
                        langue=_normalize_lang(row.get("langue", ""), row["fichier"]),
                        format=row.get("format", ""),
                        groupes=_split(row.get("groupe_acces", "")),
                        usage_test=(row.get("usage_test") or "normal").strip(),
                    )
                    self._add(meta)
        else:
            log.warning("Inventaire introuvable : %s", inventory_file)

    def _add(self, meta: DocumentMeta) -> None:
        if meta.document_id in self.by_id:
            raise ValueError(f"document_id dupliqué dans l'inventaire : {meta.document_id}")
        self.by_path[meta.fichier] = meta
        self.by_id[meta.document_id] = meta

    def relative(self, path: Path) -> str:
        return path.resolve().relative_to(self.corpus_dir.resolve()).as_posix()

    def meta_for(self, path: Path) -> DocumentMeta:
        """Métadonnées d'un fichier ; à défaut d'entrée, métadonnées dérivées et marquées."""
        rel = self.relative(path)
        if rel in self.by_path:
            return self.by_path[rel]
        parts = Path(rel).parts
        famille = next((p for p in parts if p.startswith("famille_")), "")
        digest = hashlib.sha1(rel.encode()).hexdigest()[:6]
        meta = DocumentMeta(
            document_id=f"{slugify(Path(rel).stem)}_{digest}",
            fichier=rel,
            titre=Path(rel).stem,
            famille_equipement={"famille_1": "ventilation", "famille_2": "monitoring"}.get(famille, ""),
            langue=_normalize_lang("", rel),
            groupes=_DEFAULT_GROUPS.get(famille, ["responsables"]),
            in_inventory=False,
        )
        log.warning("Fichier absent de l'inventaire (métadonnées dérivées) : %s", rel)
        return meta

    def iter_files(self) -> list[Path]:
        return sorted(
            p for p in self.corpus_dir.rglob("*")
            if p.is_file() and p.suffix.lower() in SUPPORTED_SUFFIXES
        )

    def fingerprint(self) -> str:
        return hashlib.sha256(
            "\n".join(f"{k}|{v.model_dump_json()}" for k, v in sorted(self.by_path.items())).encode()
        ).hexdigest()[:12]


def load_inventory() -> Inventory:
    settings = get_settings()
    return Inventory(settings.corpus_dir, settings.inventory_file)
