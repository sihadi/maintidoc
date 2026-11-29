"""OCR local (Tesseract). Si le moteur est absent, l'OCR est désactivé explicitement et signalé."""

from __future__ import annotations

import logging
import os
import shutil
from functools import lru_cache
from pathlib import Path

from PIL import Image

from ..config import get_settings
from .text import clean_text

log = logging.getLogger(__name__)

_WINDOWS_CANDIDATES = [
    Path(os.environ.get("ProgramFiles", r"C:\Program Files")) / "Tesseract-OCR" / "tesseract.exe",
    Path(os.environ.get("LOCALAPPDATA", "")) / "Programs" / "Tesseract-OCR" / "tesseract.exe",
]


@lru_cache
def ocr_available() -> bool:
    try:
        import pytesseract
    except ImportError:
        return False
    binary = shutil.which("tesseract") or next((str(p) for p in _WINDOWS_CANDIDATES if p.exists()), None)
    if not binary:
        log.warning("Tesseract introuvable : OCR désactivé (pages scannées indexées uniquement en visuel).")
        return False
    pytesseract.pytesseract.tesseract_cmd = binary
    try:
        available = set(pytesseract.get_languages(config=""))
    except Exception:  # noqa: BLE001 - binaire présent mais inutilisable
        return False
    wanted = set(get_settings().ocr_languages.split("+"))
    if not wanted <= available:
        log.warning("Langues OCR manquantes : %s", ", ".join(sorted(wanted - available)))
    return True


def ocr_image(image: Image.Image) -> str:
    if not ocr_available():
        return ""
    import pytesseract

    languages = "+".join(
        lang for lang in get_settings().ocr_languages.split("+")
        if lang in set(pytesseract.get_languages(config=""))
    ) or "eng"
    gray = image.convert("L")
    if min(gray.size) < 600:  # petites photos de panneaux : agrandir améliore nettement l'OCR
        factor = 600 / min(gray.size)
        gray = gray.resize((int(gray.width * factor), int(gray.height * factor)))
    try:
        return clean_text(pytesseract.image_to_string(gray, lang=languages, timeout=60))
    except RuntimeError:  # timeout
        return ""
