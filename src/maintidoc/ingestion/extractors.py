"""Extraction multimodale : PDF (texte, tableaux, figures, pages scannées), images et vidéos.

Chaque élément conserve : document_id, version, page (ou horodatage), element_id stable,
équipements, famille et groupes d'accès (§4.1). Les éléments visuels gardent leur image
d'origine dans le magasin d'assets pour être transmis au VLM.
"""

from __future__ import annotations

import hashlib
import io
import logging
import re
from collections.abc import Iterator
from pathlib import Path

import pymupdf
from PIL import Image

from ..config import get_settings
from ..schemas import DocumentMeta, Element, ElementType
from ..storage import get_asset_store
from .ocr import ocr_available, ocr_image
from .text import chunk_text, clean_text, detect_language

log = logging.getLogger(__name__)

IMAGE_SUFFIXES = {".jpg", ".jpeg", ".png", ".webp"}
VIDEO_SUFFIXES = {".mp4", ".mov", ".webm", ".mkv", ".avi"}
_CAPTION = re.compile(r"^\s*(fig(ure)?\.?|figura|abb(ildung)?\.?|illustration|schéma|tableau|table)\s*[\dA-Z]",
                      re.IGNORECASE)


def _base(meta: DocumentMeta, source: str) -> dict:
    return {
        "document_id": meta.document_id, "title": meta.titre, "version": meta.version,
        "famille": meta.famille_equipement, "equipement_ids": meta.equipement_ids,
        "groupes": meta.groupes, "usage_test": meta.usage_test, "source_path": source,
    }


def _png(image: Image.Image, max_side: int = 1280) -> bytes:
    image = image.convert("RGB")
    image.thumbnail((max_side, max_side))
    buffer = io.BytesIO()
    image.save(buffer, format="PNG", optimize=True)
    return buffer.getvalue()


def _store(key: str, image: Image.Image) -> str:
    return get_asset_store().put(key, _png(image))


# --------------------------------------------------------------------------------------
# PDF
# --------------------------------------------------------------------------------------


def _page_text(page: pymupdf.Page) -> str:
    blocks = page.get_text("blocks", sort=True)
    return clean_text("\n\n".join(b[4] for b in blocks if b[6] == 0))


def _captions(page_text: str) -> list[str]:
    return [line.strip() for line in page_text.splitlines() if _CAPTION.match(line)][:6]


def _figure_context(page: pymupdf.Page, xref: int, max_chars: int = 350) -> str:
    """Texte qui entoure une figure : titre de section le plus proche au-dessus + paragraphe voisin.

    Sans ce contexte, une figure d'étape (« 1 », « 3 ») serait introuvable par une question textuelle.
    """
    try:
        rects = page.get_image_rects(xref)
    except Exception:  # noqa: BLE001
        rects = []
    if not rects:
        return ""
    rect = rects[0]
    blocks = [b for b in page.get_text("blocks", sort=True) if b[6] == 0 and len(b[4].strip()) > 3]
    above = [b for b in blocks if b[3] <= rect.y0 + 5]
    beside = [b for b in blocks if b[1] < rect.y1 and b[3] > rect.y0 and (b[2] <= rect.x0 or b[0] >= rect.x1)]
    # Titre de section : dernier bloc court situé au-dessus de la figure.
    heading = next((b[4] for b in reversed(above) if len(b[4].strip()) <= 80), "")
    nearest = sorted(above, key=lambda b: rect.y0 - b[3])[:1] + beside[:1]
    parts = [clean_text(heading)] + [clean_text(b[4]) for b in nearest if b[4] != heading]
    return " ".join(dict.fromkeys(p for p in parts if p))[:max_chars]


def extract_pdf(path: Path, meta: DocumentMeta) -> Iterator[Element]:
    settings = get_settings()
    base = _base(meta, meta.fichier)
    seen_images: set[str] = set()
    with pymupdf.open(path) as doc:
        doc_lang = meta.langue
        for page in doc:
            number = page.number + 1
            prefix = f"{meta.document_id}:p{number}"
            text = _page_text(page)
            lang = detect_language(text, doc_lang)

            # Page scannée : rendu + OCR, la page entière devient un élément visuel.
            if len(text) < 80 and page.get_images():
                pix = page.get_pixmap(dpi=150)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                ocr = ocr_image(image)
                yield Element(element_id=f"{prefix}:scan", element_type=ElementType.PAGE_SCAN, page=number,
                              text=ocr, lang=detect_language(ocr, doc_lang),
                              asset_key=_store(f"{meta.document_id}/p{number}_scan.png", image), **base)
                if ocr:
                    for i, chunk in enumerate(chunk_text(ocr, settings.chunk_size, settings.chunk_overlap)):
                        yield Element(element_id=f"{prefix}:ocr{i}", element_type=ElementType.TEXT, page=number,
                                      text=chunk, lang=lang, **base)
                continue

            # Tableaux (codes d'alarme, plannings de maintenance…) conservés en Markdown.
            if settings.extract_tables:
                try:
                    tables = page.find_tables().tables
                except Exception:  # noqa: BLE001 - détecteur de tableaux non bloquant
                    tables = []
                for t_index, table in enumerate(tables[:6]):
                    try:
                        markdown = clean_text(table.to_markdown())
                    except Exception:  # noqa: BLE001
                        continue
                    if len(markdown) >= 40:
                        yield Element(element_id=f"{prefix}:tab{t_index}", element_type=ElementType.TABLE,
                                      page=number, text=markdown[:4000], lang=lang, **base)

            for i, chunk in enumerate(chunk_text(text, settings.chunk_size, settings.chunk_overlap)):
                yield Element(element_id=f"{prefix}:t{i}", element_type=ElementType.TEXT, page=number,
                              text=chunk, lang=lang, **base)

            # Figures : images intégrées de taille significative (logos et pictos filtrés).
            captions = _captions(text)
            kept = 0
            for info in page.get_images(full=True):
                if kept >= settings.max_figures_per_page:
                    break
                xref, width, height = info[0], info[2], info[3]
                if min(width, height) < settings.min_figure_side:
                    continue
                try:
                    raw = doc.extract_image(xref)["image"]
                except Exception:  # noqa: BLE001
                    continue
                digest = hashlib.sha1(raw).hexdigest()
                if digest in seen_images:  # en-têtes répétés
                    continue
                seen_images.add(digest)
                try:
                    image = Image.open(io.BytesIO(raw))
                    image.load()
                except Exception:  # noqa: BLE001
                    continue
                ocr = ocr_image(image)
                context = _figure_context(page, xref)
                description = " ".join(filter(None, [f"Figure p.{number} – {meta.titre}.", context, *captions[:2],
                                                     f"Texte dans l'image : {ocr}" if len(ocr) > 3 else ""]))
                yield Element(element_id=f"{prefix}:fig{kept}", element_type=ElementType.FIGURE, page=number,
                              text=description, lang=lang,
                              asset_key=_store(f"{meta.document_id}/p{number}_fig{kept}.png", image), **base)
                kept += 1

            # Page riche en dessins vectoriels sans image : on garde un rendu (schémas).
            if kept == 0 and len(page.get_drawings()) > 150:
                pix = page.get_pixmap(dpi=110)
                image = Image.open(io.BytesIO(pix.tobytes("png")))
                yield Element(element_id=f"{prefix}:fig_vec", element_type=ElementType.FIGURE, page=number,
                              text=" ".join([f"Schéma p.{number} – {meta.titre}", *captions[:2]]), lang=lang,
                              asset_key=_store(f"{meta.document_id}/p{number}_vec.png", image), **base)


# --------------------------------------------------------------------------------------
# Images autonomes (photos de panneaux, écrans, voyants)
# --------------------------------------------------------------------------------------


def extract_image(path: Path, meta: DocumentMeta) -> Iterator[Element]:
    with Image.open(path) as image:
        image = image.convert("RGB")
        ocr = ocr_image(image)
        key = _store(f"{meta.document_id}/image.png", image)
    equipment = ", ".join(meta.equipement_ids)
    text = " ".join(filter(None, [f"Photo {meta.titre}", f"équipement {equipment}" if equipment else "", ocr]))
    yield Element(element_id=f"{meta.document_id}:img", element_type=ElementType.IMAGE, page=1, text=text,
                  lang=detect_language(ocr, meta.langue), asset_key=key, **_base(meta, meta.fichier))


# --------------------------------------------------------------------------------------
# Vidéos : trames clés horodatées + transcription audio horodatée
# --------------------------------------------------------------------------------------


def _keyframes(path: Path, interval_s: float, max_frames: int) -> Iterator[tuple[float, Image.Image]]:
    import cv2

    capture = cv2.VideoCapture(str(path))
    if not capture.isOpened():
        raise RuntimeError(f"Vidéo illisible : {path}")
    fps = capture.get(cv2.CAP_PROP_FPS) or 25.0
    duration = (capture.get(cv2.CAP_PROP_FRAME_COUNT) or 0) / fps
    interval = max(interval_s, duration / max_frames if duration else interval_s)
    previous = None
    t = 1.0
    while t < max(duration, 1.0):
        capture.set(cv2.CAP_PROP_POS_MSEC, t * 1000)
        ok, frame = capture.read()
        if not ok:
            break
        small = cv2.resize(cv2.cvtColor(frame, cv2.COLOR_BGR2GRAY), (64, 36))
        hist = cv2.calcHist([small], [0], None, [32], [0, 256])
        cv2.normalize(hist, hist)
        # Changement de scène : on ignore les trames quasi identiques à la précédente.
        if previous is None or cv2.compareHist(previous, hist, cv2.HISTCMP_CORREL) < 0.97:
            previous = hist
            yield t, Image.fromarray(cv2.cvtColor(frame, cv2.COLOR_BGR2RGB))
        t += interval
    capture.release()


_WHISPER = None


def _decode_audio(path: Path, rate: int = 16000):
    """Piste audio → signal mono float32 16 kHz (décodage PyAV direct, indépendant de la version de faster-whisper)."""
    import av
    import numpy as np

    chunks = []
    with av.open(str(path)) as container:
        if not container.streams.audio:
            return np.zeros(0, dtype=np.float32)
        resampler = av.AudioResampler(format="s16", layout="mono", rate=rate)
        for frame in container.decode(audio=0):
            for resampled in resampler.resample(frame):
                chunks.append(resampled.to_ndarray().reshape(-1))
        for resampled in resampler.resample(None):
            chunks.append(resampled.to_ndarray().reshape(-1))
    if not chunks:
        return np.zeros(0, dtype=np.float32)
    return np.concatenate(chunks).astype(np.float32) / 32768.0


def _whisper_model_path() -> str:
    """Modèle local (data/models/faster-whisper-<taille>) s'il existe, sinon identifiant téléchargeable."""
    settings = get_settings()
    local = settings.data_dir / "models" / f"faster-whisper-{settings.whisper_model}"
    return str(local) if (local / "model.bin").exists() else settings.whisper_model


def _transcribe(path: Path) -> tuple[list[tuple[float, float, str]], str]:
    global _WHISPER
    from faster_whisper import WhisperModel

    if _WHISPER is None:
        _WHISPER = WhisperModel(_whisper_model_path(), device="cpu", compute_type="int8")
    audio = _decode_audio(path)
    if audio.size == 0:
        return [], ""
    segments, info = _WHISPER.transcribe(audio, vad_filter=True, beam_size=1)
    return [(s.start, s.end, s.text.strip()) for s in segments if s.text.strip()], info.language


def _windows(segments: list[tuple[float, float, str]], span_s: float = 45.0) -> list[tuple[float, float, str]]:
    windows: list[tuple[float, float, str]] = []
    start, end, parts = None, 0.0, []
    for s, e, text in segments:
        if start is None:
            start = s
        parts.append(text)
        end = e
        if end - start >= span_s:
            windows.append((start, end, " ".join(parts)))
            start, parts = None, []
    if parts and start is not None:
        windows.append((start, end, " ".join(parts)))
    return windows


def extract_video(path: Path, meta: DocumentMeta) -> Iterator[Element]:
    settings = get_settings()
    base = _base(meta, meta.fichier)
    title = meta.titre or path.stem
    if settings.transcribe_videos:
        try:
            segments, language = _transcribe(path)
            for start, end, text in _windows(segments):
                yield Element(element_id=f"{meta.document_id}:t{int(start):05d}", element_type=ElementType.TRANSCRIPT,
                              start_s=round(start, 1), end_s=round(end, 1), text=f"[{title}] {text}",
                              lang=language, **base)
        except Exception as error:
            # Échec bloquant : la vidéo n'est PAS marquée complète et sera retentée (pas d'index silencieusement partiel).
            raise RuntimeError(f"Transcription impossible pour {path.name} : {error}") from error
    for index, (t, frame) in enumerate(_keyframes(path, settings.video_frame_interval_s, settings.video_max_frames)):
        ocr = ocr_image(frame) if ocr_available() else ""
        yield Element(element_id=f"{meta.document_id}:f{int(t):05d}", element_type=ElementType.VIDEO_FRAME,
                      start_s=round(t, 1), text=" ".join(filter(None, [f"Trame vidéo {title}", ocr])),
                      lang=meta.langue, asset_key=_store(f"{meta.document_id}/f{index:03d}_{int(t)}s.png", frame),
                      **base)


def extract(path: Path, meta: DocumentMeta) -> Iterator[Element]:
    suffix = path.suffix.lower()
    if suffix == ".pdf":
        return extract_pdf(path, meta)
    if suffix in IMAGE_SUFFIXES:
        return extract_image(path, meta)
    if suffix in VIDEO_SUFFIXES:
        return extract_video(path, meta)
    raise ValueError(f"Format non pris en charge : {path.suffix}")
