"""Benchmark d'extraction PDF : PyMuPDF (pipeline MaintiDoc) vs pymupdf4llm vs LlamaIndex vs LlamaParse.

Mêmes pages (8 pages annotées dans extraction_pdf_reference.json), même machine, quatre critères :
qualité (texte, listes, tableaux, figures), temps, mémoire maximale, licence.

    # environnement séparé (dépendances de comparaison hors requirements.txt)
    pip install -r eval/benchmarks/requirements-bench.txt
    python eval/benchmarks/bench_extraction_pdf.py                       # tous les outils
    python eval/benchmarks/bench_extraction_pdf.py --outils pymupdf_maintidoc pymupdf4llm

LlamaParse est un service cloud : il exige LLAMA_CLOUD_API_KEY (lu dans l'environnement ou .env, jamais
écrit dans les sorties) et envoie les pages testées aux serveurs de LlamaIndex. Sans clé, il est ignoré.

Chaque outil tourne dans un sous-processus séparé pour mesurer sa mémoire maximale (peak working set).
Sorties : eval/benchmarks/sorties_extraction/<outil>/<page>.md et resultats_extraction_pdf.csv.
"""

from __future__ import annotations

import argparse
import csv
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
REFERENCE = HERE / "extraction_pdf_reference.json"
SORTIES = HERE / "sorties_extraction"

OUTILS = {
    "pymupdf_maintidoc": {"version_pkg": "pymupdf", "licence": "AGPL-3.0 (ou licence commerciale Artifex)",
                          "description": "PyMuPDF : blocs triés + find_tables() Markdown + images ≥160 px + OCR "
                                         "Tesseract des pages scannées (équivalent du pipeline MaintiDoc)"},
    "pymupdf4llm": {"version_pkg": "pymupdf4llm", "licence": "AGPL-3.0 (ou licence commerciale Artifex)",
                    "description": "pymupdf4llm.to_markdown (titres, listes, tableaux Markdown, images)"},
    "llamaindex_pdfreader": {"version_pkg": "llama-index-readers-file", "licence": "MIT (pypdf : BSD-3)",
                             "description": "LlamaIndex PDFReader local (pypdf), texte brut par page"},
    "llamaparse": {"version_pkg": "requests", "licence": "Service cloud propriétaire, payant au-delà du quota "
                                                         "gratuit (crédits par page)",
                   "description": "LlamaParse API v2, tier cost_effective, Markdown + images intégrées, OCR fr/en"},
    "llamaparse_agentic": {"version_pkg": "requests", "licence": "Service cloud propriétaire, payant au-delà du "
                                                                 "quota gratuit (crédits par page)",
                           "description": "LlamaParse API v2, tier agentic (analyse par modèle), Markdown + images"},
}


# ------------------------------------------------------------------------------------------------
# Workers (un sous-processus par outil)
# ------------------------------------------------------------------------------------------------


def _tesseract():
    import shutil

    import pytesseract

    binary = shutil.which("tesseract") or r"C:\Program Files\Tesseract-OCR\tesseract.exe"
    pytesseract.pytesseract.tesseract_cmd = binary
    return pytesseract


def run_pymupdf_maintidoc(path: Path, page: int) -> tuple[str, int]:
    import io

    import pymupdf
    from PIL import Image

    with pymupdf.open(path) as doc:
        p = doc[page - 1]
        blocks = p.get_text("blocks", sort=True)
        text = "\n\n".join(b[4] for b in blocks if b[6] == 0)
        if len(text.strip()) < 80 and p.get_images():  # page scannée -> OCR (comme ingestion/extractors.py)
            image = Image.open(io.BytesIO(p.get_pixmap(dpi=150).tobytes("png")))
            return _tesseract().image_to_string(image.convert("L"), lang="fra+eng"), 0
        tables = []
        for table in p.find_tables().tables[:6]:
            tables.append(table.to_markdown())
        seen, n = set(), 0
        for info in p.get_images(full=True):
            if min(info[2], info[3]) < 160:
                continue
            raw = doc.extract_image(info[0])["image"]
            if raw in seen:
                continue
            seen.add(raw)
            n += 1
        if n == 0 and len(p.get_drawings()) > 150:
            n = 1  # rendu de la page vectorielle
        return text + "\n\n" + "\n\n".join(tables), n


def run_pymupdf4llm(path: Path, page: int) -> tuple[str, int]:
    import tempfile

    import pymupdf4llm

    with tempfile.TemporaryDirectory() as tmp:
        md = pymupdf4llm.to_markdown(str(path), pages=[page - 1], write_images=True, image_path=tmp,
                                     show_progress=False)
    return md, len(re.findall(r"!\[[^\]]*\]\(", md))


def run_llamaindex_pdfreader(path: Path, page: int) -> tuple[str, int]:
    from llama_index.readers.file import PDFReader

    docs = PDFReader(return_full_document=False).load_data(file=path)
    return docs[page - 1].text, 0


def _api_key() -> str:
    key = os.environ.get("LLAMA_CLOUD_API_KEY", "")
    env = ROOT / ".env"
    if not key and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.strip().startswith("LLAMA_CLOUD_API_KEY="):
                key = line.split("=", 1)[1].strip().strip('"')
    return key


_LLAMAPARSE_V2 = "https://api.cloud.llamaindex.ai/api/v2/parse"


def _llamaparse_v2(path: Path, page: int, tier: str) -> tuple[str, int]:
    """API Parse v2 (REST) : la v1 du SDK llama-cloud-services est refusée pour les nouveaux comptes."""
    import requests

    headers = {"Authorization": f"Bearer {_api_key()}"}
    configuration = {"tier": tier, "version": "latest", "page_ranges": {"target_pages": str(page)},  # 1-indexé
                     "processing_options": {"ocr_parameters": {"languages": ["fr", "en"]}},
                     "output_options": {"images_to_save": ["embedded"]}}
    for attempt in range(3):  # envoi de gros PDF : erreurs réseau transitoires (ex. HTTP 499) réessayées
        with path.open("rb") as handle:
            created = requests.post(f"{_LLAMAPARSE_V2}/upload", headers=headers, files={"file": handle},
                                    data={"configuration": json.dumps(configuration)}, timeout=300)
        if created.ok or created.status_code < 499:
            break
        time.sleep(5 * (attempt + 1))
    created.raise_for_status()
    job_id = created.json()["id"]
    for _ in range(200):
        result = requests.get(f"{_LLAMAPARSE_V2}/{job_id}", headers=headers, timeout=60,
                              params={"expand": "markdown,images_content_metadata"}).json()
        status = result["job"]["status"]
        if status in ("COMPLETED", "FAILED", "CANCELLED"):
            break
        time.sleep(2)
    if status != "COMPLETED":
        raise RuntimeError(f"LlamaParse {status}: {result['job'].get('error_message')}")
    md = "\n\n".join(p.get("markdown") or "" for p in result["markdown"]["pages"])
    return md, int(result["images_content_metadata"]["total_count"])


def run_llamaparse(path: Path, page: int) -> tuple[str, int]:
    return _llamaparse_v2(path, page, "cost_effective")


def run_llamaparse_agentic(path: Path, page: int) -> tuple[str, int]:
    return _llamaparse_v2(path, page, "agentic")


def worker(outil: str) -> None:
    import psutil

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    fn = globals()[f"run_{outil}"]
    out: dict[str, dict] = {}
    for item in reference["pages"]:
        start = time.perf_counter()
        try:
            text, images = fn(CORPUS / item["fichier"], item["page"])
            error = ""
        except Exception as exc:  # noqa: BLE001 - l'échec d'un outil sur une page est un résultat
            text, images, error = "", 0, f"{type(exc).__name__}: {exc}"[:300]
        out[item["id"]] = {"texte": text, "images": images, "duree_s": round(time.perf_counter() - start, 2),
                           "erreur": error}
    info = psutil.Process().memory_info()
    peak = getattr(info, "peak_wset", None) or info.rss
    print(json.dumps({"pages": out, "memoire_mo": round(peak / 2**20)}, ensure_ascii=False))


# ------------------------------------------------------------------------------------------------
# Notation
# ------------------------------------------------------------------------------------------------

_QUOTES = str.maketrans({"’": "'", "‘": "'", "«": '"', "»": '"', "“": '"', "”": '"', "–": "-", "—": "-",
                         "\u00a0": " ", "\u202f": " "})


def norm(text: str) -> str:
    text = unicodedata.normalize("NFKC", text).translate(_QUOTES).lower()
    text = re.sub(r"[*_`#]", "", text)
    text = re.sub(r"<br\s*/?>", " ", text)
    return re.sub(r"\s+", " ", text).strip()


def score_phrases(text: str, phrases: list[str]) -> float | None:
    if not phrases:
        return None
    flat = norm(text)
    return sum(norm(p) in flat for p in phrases) / len(phrases)


_MARKER = r"(?:[-*•▪●◦]|\d{1,2}[.)])\s*"


def score_listes(text: str, items: list[str]) -> float | None:
    """Un item compte si son texte suit immédiatement une puce ou un numéro (structure de liste conservée)."""
    if not items:
        return None
    lines = [norm(line) for line in re.split(r"\n|<br\s*/?>|</?li>", text)]
    ok = 0
    for item in items:
        target = re.escape(norm(item)[:35])
        if any(re.search(rf"(?:^|\| ?){_MARKER}{target}", line) for line in lines):
            ok += 1
    return ok / len(items)


def _rows(text: str) -> list[str]:
    rows = [norm(line) for line in text.splitlines() if "|" in line]
    rows += [norm(re.sub(r"<[^>]+>", " | ", tr)) for tr in re.findall(r"<tr.*?</tr>", text, flags=re.S | re.I)]
    return rows


def score_tableaux(text: str, rows: list[list[str]]) -> float | None:
    """Une ligne attendue compte si toutes ses cellules figurent dans une même ligne de tableau restituée."""
    if not rows:
        return None
    restored = _rows(text)
    return sum(any(all(norm(c) in r for c in row) for r in restored) for row in rows) / len(rows)


def score_figures(n: int, expected: int | None) -> float | None:
    if not expected:
        return None
    return min(n, expected) / expected


def mean(values: list[float | None]) -> float | None:
    values = [v for v in values if v is not None]
    return round(sum(values) / len(values), 3) if values else None


def version_of(package: str) -> str:
    from importlib.metadata import PackageNotFoundError, version

    try:
        return version(package)
    except PackageNotFoundError:
        return "?"


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--outils", nargs="*", default=list(OUTILS))
    parser.add_argument("--worker", choices=list(OUTILS))
    args = parser.parse_args()
    if args.worker:
        worker(args.worker)
        return

    reference = json.loads(REFERENCE.read_text(encoding="utf-8"))
    lignes, synthese = [], []
    for outil in args.outils:
        if outil.startswith("llamaparse") and not _api_key():
            print("llamaparse ignoré : LLAMA_CLOUD_API_KEY absente.")
            continue
        print(f"→ {outil} …", flush=True)
        proc = subprocess.run([sys.executable, __file__, "--worker", outil], capture_output=True, text=True,
                              encoding="utf-8", env={**os.environ, "PYTHONIOENCODING": "utf-8"})
        if proc.returncode != 0:
            print(proc.stderr[-2000:])
            continue
        data = json.loads(proc.stdout.strip().splitlines()[-1])
        (SORTIES / outil).mkdir(parents=True, exist_ok=True)
        scores: dict[str, list] = {"phrases": [], "listes": [], "tableaux": [], "figures": []}
        duree = 0.0
        for item in reference["pages"]:
            res = data["pages"][item["id"]]
            (SORTIES / outil / f"{item['id']}.md").write_text(res["texte"], encoding="utf-8")
            row = {"outil": outil, "page": item["id"], "cas": item["cas"],
                   "phrases": score_phrases(res["texte"], item["phrases"]),
                   "listes": score_listes(res["texte"], item["listes"]),
                   "tableaux": score_tableaux(res["texte"], item["tableaux"]),
                   "figures": score_figures(res["images"], item["figures"]),
                   "images_extraites": res["images"], "duree_s": res["duree_s"], "erreur": res["erreur"]}
            for key in scores:
                scores[key].append(row[key])
            duree += res["duree_s"]
            lignes.append(row)
        crit = {k: mean(v) for k, v in scores.items()}
        synthese.append({"outil": outil, "version": "API v2 (latest)" if outil.startswith("llamaparse") else version_of(OUTILS[outil]["version_pkg"]), **crit,
                         "qualite_globale": mean(list(crit.values())), "duree_totale_s": round(duree, 1),
                         "memoire_max_mo": data["memoire_mo"], "licence": OUTILS[outil]["licence"],
                         "description": OUTILS[outil]["description"]})
        print(json.dumps(synthese[-1], ensure_ascii=False))

    if not synthese:
        return
    done = {s["outil"] for s in synthese}
    for name, rows in (("resultats_extraction_pdf.csv", lignes), ("synthese_extraction_pdf.csv", synthese)):
        path = HERE / name
        previous = []
        if path.exists():  # on conserve les résultats des outils non relancés
            with path.open(encoding="utf-8") as handle:
                previous = [r for r in csv.DictReader(handle) if r["outil"] not in done]
        with path.open("w", newline="", encoding="utf-8") as handle:
            writer = csv.DictWriter(handle, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(previous + rows)
    print(f"\nRésultats : {HERE / 'synthese_extraction_pdf.csv'}")


if __name__ == "__main__":
    main()
