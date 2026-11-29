"""Script unique d'ingestion (livrable 2, §2.1) : relance toute la chaîne depuis le dossier du corpus.

    python scripts/ingest.py --corpus corpus/                  # tout le corpus (reprise automatique)
    python scripts/ingest.py --corpus corpus/ --only synthetique --limit 5   # « commencez petit »
    python scripts/ingest.py --corpus corpus/ --force          # réindexe même les fichiers déjà complets

Étapes : lecture de inventaire.csv → extraction PyMuPDF (texte, tableaux, figures, pages vectorielles)
→ OCR Tesseract des pages scannées → découpage → embeddings BGE-M3 (texte) et CLIP (images)
→ Qdrant (métadonnées en charge utile) + base SQL + images d'origine (disque ou MinIO).
Le résumé (durée, nombre d'éléments par type, modèles) est écrit dans data/index_manifest.json.
"""

from __future__ import annotations

import argparse
import json
import logging
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--corpus", default="corpus", help="dossier du corpus contenant inventaire.csv")
    parser.add_argument("--inventaire", default=None, help="chemin de l'inventaire (défaut : <corpus>/inventaire.csv)")
    parser.add_argument("--only", nargs="*", help="ne traiter que les chemins contenant ces fragments")
    parser.add_argument("--limit", type=int, default=0, help="nombre maximal de fichiers")
    parser.add_argument("--force", action="store_true", help="réindexer aussi les fichiers déjà complets")
    parser.add_argument("--sans-transcription", action="store_true", help="ne pas transcrire l'audio des vidéos")
    args = parser.parse_args()

    corpus = Path(args.corpus).resolve()
    if not (corpus / "inventaire.csv").exists() and not args.inventaire:
        parser.error(f"{corpus}/inventaire.csv introuvable")
    os.environ["MAINTIDOC_CORPUS_DIR"] = str(corpus)
    os.environ["MAINTIDOC_INVENTORY_FILE"] = str(Path(args.inventaire).resolve() if args.inventaire
                                                 else corpus / "inventaire.csv")
    if args.sans_transcription:
        os.environ["MAINTIDOC_TRANSCRIBE_VIDEOS"] = "false"
    logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s : %(message)s")

    from maintidoc.indexation.pipeline import Indexer

    indexer = Indexer()
    files = indexer.inventory.iter_files()
    if args.only:
        files = [f for f in files if any(t.lower() in f.as_posix().lower() for t in args.only)]
    if args.limit:
        files = files[: args.limit]
    summary = indexer.run(files, resume=not args.force,
                          progress=lambda i, n, name: print(f"[{i}/{n}] {name}", flush=True))
    print(json.dumps(summary, indent=2, ensure_ascii=False))
    sys.exit(1 if summary["errors"] else 0)


if __name__ == "__main__":
    main()
