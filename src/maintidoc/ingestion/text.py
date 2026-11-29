"""Nettoyage, découpage et détection de langue légère (aucune dépendance externe)."""

from __future__ import annotations

import re

_STOPWORDS = {
    "fr": {"le", "la", "les", "des", "est", "pour", "avec", "une", "du", "dans", "que", "sur", "pas", "vous"},
    "en": {"the", "and", "is", "for", "with", "of", "to", "this", "that", "are", "be", "not", "you", "on"},
    "es": {"el", "los", "para", "con", "del", "una", "por", "las", "que", "se", "es", "no"},
    "de": {"der", "die", "das", "und", "ist", "nicht", "mit", "für", "den", "ein", "eine", "sie"},
}
_WORD = re.compile(r"[a-zà-ÿßñ]+", re.IGNORECASE)


def clean_text(text: str) -> str:
    """Normalise le texte PDF/OCR en conservant la ponctuation technique et les sauts de ligne utiles."""
    text = text.replace("­", "").replace(" ", " ").replace("�", "")
    text = re.sub(r"(\w)-\n(\w)", r"\1\2", text)  # césures
    text = re.sub(r"[ \t\f\v]+", " ", text)
    text = re.sub(r"\n{3,}", "\n\n", text)
    return text.strip()


def detect_language(text: str, default: str = "") -> str:
    words = [w.lower() for w in _WORD.findall(text[:4000])]
    if len(words) < 8:
        return default
    scores = {lang: sum(w in stops for w in words) for lang, stops in _STOPWORDS.items()}
    lang, score = max(scores.items(), key=lambda item: item[1])
    return lang if score >= 3 else default


def chunk_text(text: str, chunk_size: int = 1000, overlap: int = 150) -> list[str]:
    """Découpe en respectant d'abord les paragraphes, puis les phrases, puis les mots.

    Les procédures numérotées et les lignes de tableaux restent ainsi dans un même
    passage autant que possible ; le chevauchement évite de couper une condition d'alarme.
    """
    if chunk_size <= 0 or not 0 <= overlap < chunk_size:
        raise ValueError("chunk_size doit être positif et 0 <= overlap < chunk_size")
    text = clean_text(text)
    if not text:
        return []
    units: list[str] = []
    for paragraph in re.split(r"\n\s*\n", text):
        paragraph = paragraph.strip()
        if len(paragraph) <= chunk_size:
            units.append(paragraph)
            continue
        for sentence in re.split(r"(?<=[.!?;:])\s+|\n", paragraph):
            sentence = sentence.strip()
            while len(sentence) > chunk_size:  # phrase anormalement longue (tableaux aplatis)
                cut = sentence.rfind(" ", 0, chunk_size)
                cut = cut if cut > chunk_size // 2 else chunk_size
                units.append(sentence[:cut].strip())
                sentence = sentence[cut:].strip()
            if sentence:
                units.append(sentence)

    chunks: list[str] = []
    current = ""
    for unit in units:
        candidate = f"{current}\n{unit}" if current else unit
        if len(candidate) <= chunk_size:
            current = candidate
            continue
        if current:
            chunks.append(current)
            tail = current[-overlap:] if overlap else ""
            tail = tail[tail.find(" ") + 1:] if " " in tail else tail
            current = f"{tail}\n{unit}" if tail and len(tail) + len(unit) + 1 <= chunk_size else unit
        else:
            current = unit
    if current:
        chunks.append(current)
    return [c.strip() for c in chunks if c.strip()]
