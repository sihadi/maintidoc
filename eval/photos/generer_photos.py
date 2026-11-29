"""Génère les photos de test (questions avec photo) de façon reproductible.

Chaque photo est un recadrage d'une figure du corpus, dégradé pour simuler une prise de vue au
téléphone (rotation, luminosité, flou léger, compression JPEG) : elle n'est donc jamais identique
à l'image indexée, ce qui évite une évaluation trop facile de la recherche par photo.

    python eval/photos/generer_photos.py
"""

from __future__ import annotations

import io
from pathlib import Path

import pymupdf
from PIL import Image, ImageEnhance, ImageFilter

ROOT = Path(__file__).resolve().parents[2]
OUT = Path(__file__).resolve().parent

# (nom, fichier, page, sélection) ; sélection = indice d'image intégrée, ou rectangle relatif (x0, y0, x1, y1)
PHOTOS = [
    ("q16.jpg", "documents/famille_1/astral_100_150/FR/astral-100-150_user-guide_fre_fre.pdf", 11, "largest"),
    ("q17.jpg", "documents/famille_1/astral_100_150/EN/astral-100-150-cleaning-maintenance.pdf", 5,
     (0.17, 0.46, 0.37, 0.60)),
    ("q18.jpg", "documents/famille_1/astral_100_150/FR/astral.pdf", 10, (0.26, 0.62, 0.76, 0.83)),
    ("q19.jpg", "documents/famille_2/Sentec/FR/HB-005773-n-HBQ-18-V2-SDMS_InstructionManual_FR_web.pdf", 32,
     (0.50, 0.03, 0.67, 0.33)),
    ("q20.jpg", "documents/famille_1/trilogy_evo/FR/notice-utilisation-Trilogy-Evo.pdf", 104, "largest"),
]


def crop(page: pymupdf.Page, selection) -> Image.Image:
    if selection == "largest":
        rects = [r for img in page.get_images(full=True) for r in page.get_image_rects(img[0])]
        rect = max(rects, key=lambda r: r.width * r.height)
    else:
        w, h = page.rect.width, page.rect.height
        rect = pymupdf.Rect(selection[0] * w, selection[1] * h, selection[2] * w, selection[3] * h)
    pix = page.get_pixmap(dpi=170, clip=rect)
    return Image.open(io.BytesIO(pix.tobytes("png"))).convert("RGB")


def degrade(image: Image.Image, seed: int) -> bytes:
    image = image.rotate(3 + seed % 3, expand=True, fillcolor=(235, 235, 228))
    image = ImageEnhance.Brightness(image).enhance(0.88 + 0.04 * (seed % 3))
    image = ImageEnhance.Contrast(image).enhance(0.9)
    image = image.filter(ImageFilter.GaussianBlur(0.8))
    image.thumbnail((900, 900))
    buffer = io.BytesIO()
    image.save(buffer, format="JPEG", quality=70)
    return buffer.getvalue()


def main() -> None:
    for seed, (name, fichier, page, selection) in enumerate(PHOTOS):
        with pymupdf.open(ROOT / "corpus" / fichier) as doc:
            (OUT / name).write_bytes(degrade(crop(doc[page - 1], selection), seed))
        print(name, "<-", fichier, f"p.{page}")


if __name__ == "__main__":
    main()
