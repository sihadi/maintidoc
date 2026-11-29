"""Benchmark OCR local sur les PDF scannés du corpus : Tesseract vs EasyOCR vs RapidOCR.

Mêmes pages (5 pages pdf_scanne rendues à 200 dpi), même machine, réglages par défaut de chaque outil.
Qualité = similarité floue moyenne des lignes de référence (ocr_reference.json) + taux de lignes
retrouvées à ≥ 90 %. Temps et mémoire maximale mesurés dans un sous-processus par outil.

    pip install -r eval/benchmarks/requirements-bench.txt
    python eval/benchmarks/bench_ocr.py [--outils tesseract easyocr rapidocr]
"""

from __future__ import annotations

import argparse
import csv
import io
import json
import os
import re
import subprocess
import sys
import time
import unicodedata
from pathlib import Path

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
CORPUS = ROOT / "corpus"
REFERENCE = HERE / "ocr_reference.json"
SORTIES = HERE / "sorties_ocr"
DPI = 200

OUTILS = {
    "tesseract": {"version_pkg": "pytesseract", "licence": "Apache-2.0",
                  "description": "Tesseract 5 (LSTM), langues fra+eng, moteur retenu dans ingestion/ocr.py"},
    "easyocr": {"version_pkg": "easyocr", "licence": "Apache-2.0",
                "description": "EasyOCR (CRAFT + CRNN, PyTorch CPU), langues fr+en"},
    "rapidocr": {"version_pkg": "rapidocr-onnxruntime", "licence": "Apache-2.0",
                 "description": "RapidOCR (PP-OCR sur ONNX Runtime), modèles par défaut"},
}


def render(item: dict):
    import pymupdf
    from PIL import Image

    with pymupdf.open(CORPUS / item["fichier"]) as doc:
        png = doc[item["page"] - 1].get_pixmap(dpi=DPI).tobytes("png")
    return Image.open(io.BytesIO(png)).convert("RGB")


def make_engine(outil: str):
    if outil == "tesseract":
        import shutil

        import pytesseract

        pytesseract.pytesseract.tesseract_cmd = shutil.which("tesseract") or \
            r"C:\Program Files\Tesseract-OCR\tesseract.exe"
        return lambda image: pytesseract.image_to_string(image, lang="fra+eng")
    if outil == "easyocr":
        import easyocr
        import numpy as np

        reader = easyocr.Reader(["fr", "en"], gpu=False, verbose=False)
        return lambda image: "\n".join(reader.readtext(np.array(image), detail=0, paragraph=True))
    if outil == "rapidocr":
        import numpy as np
        from rapidocr_onnxruntime import RapidOCR

        engine = RapidOCR()

        def run(image):
            result, _ = engine(np.array(image))
            return "\n".join(line[1] for line in (result or []))

        return run
    raise ValueError(outil)


def worker(outil: str) -> None:
    import psutil

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    start = time.perf_counter()
    engine = make_engine(outil)
    init = time.perf_counter() - start
    out = {}
    for item in reference["pages"]:
        image = render(item)
        t = time.perf_counter()
        try:
            text, error = engine(image), ""
        except Exception as exc:  # noqa: BLE001
            text, error = "", f"{type(exc).__name__}: {exc}"[:300]
        out[item["id"]] = {"texte": text, "duree_s": round(time.perf_counter() - t, 2), "erreur": error}
    info = psutil.Process().memory_info()
    print(json.dumps({"pages": out, "init_s": round(init, 1),
                      "memoire_mo": round((getattr(info, "peak_wset", None) or info.rss) / 2**20)},
                     ensure_ascii=False))


_QUOTES = str.maketrans({"’": "'", "‘": "'", "«": '"', "»": '"', "“": '"', "”": '"', "–": "-", "—": "-",
                         "\u00a0": " ", "\u202f": " "})


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    return re.sub(r"\s+", " ", text).strip()


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--outils", nargs="*", default=list(OUTILS))
    parser.add_argument("--worker", choices=list(OUTILS))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return

    from importlib.metadata import version

    from rapidfuzz import fuzz

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    lignes, synthese = [], []
    for outil in args.outils:
        print(f"→ {outil} …", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", outil], capture_output=True, text=True,
                              encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            continue
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        (SORTIES / outil).mkdir(parents=True, exist_ok=True)
        sims, hits, total_s = [], [], 0.0
        for item in reference["pages"]:
            res = data["pages"][item["id"]]
            (SORTIES / outil / f"{item['id']}.txt").write_text(res["texte"], encoding="utf-8")
            text = norm(res["texte"])
            scores = [fuzz.partial_ratio(norm(line), text) if text else 0.0 for line in item["lignes"]]
            sim = sum(scores) / len(scores)
            found = sum(s >= 90 for s in scores) / len(scores)
            sims.append(sim)
            hits.append(found)
            total_s += res["duree_s"]
            lignes.append({"outil": outil, "page": item["id"], "cas": item["cas"], "similarite": round(sim, 1),
                           "lignes_retrouvees": round(found, 2), "duree_s": res["duree_s"], "erreur": res["erreur"]})
        synthese.append({"outil": outil, "version": version(OUTILS[outil]["version_pkg"]),
                         "similarite_moyenne": round(sum(sims) / len(sims), 1),
                         "lignes_retrouvees": round(sum(hits) / len(hits), 2),
                         "duree_pages_s": round(total_s, 1), "chargement_s": data["init_s"],
                         "memoire_max_mo": data["memoire_mo"], "licence": OUTILS[outil]["licence"],
                         "description": OUTILS[outil]["description"]})
        print(json.dumps(synthese[-1], ensure_ascii=False))
    for name, rows in (("resultats_ocr.csv", lignes), ("synthese_ocr.csv", synthese)):
        with (HERE / name).open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


if __name__ == "__main__":
    main()
