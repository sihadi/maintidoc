"""Ligne de commande : indexation, question, serveur MCP, utilitaires."""

from __future__ import annotations

import argparse
import json
import logging
import sys
from datetime import UTC, datetime
from pathlib import Path


def _index(args: argparse.Namespace) -> None:
    from .config import get_settings
    from .indexation.pipeline import Indexer
    from .tracking import log_run

    settings = get_settings()
    if args.no_transcription:
        settings.transcribe_videos = False
    if args.no_tables:
        settings.extract_tables = False
    indexer = Indexer()
    files = [Path(p).resolve() for p in args.paths] if args.paths else indexer.inventory.iter_files()
    if args.only:
        files = [f for f in files if any(token.lower() in str(f).lower() for token in args.only)]
    if args.limit:
        files = files[: args.limit]
    summary = indexer.run(files, progress=lambda i, n, name: print(f"[{i}/{n}] {name}", flush=True),
                          resume=args.resume)
    log_run("index", metrics={"files": summary["files"], "duration_s": summary["duration_s"],
                              "errors": len(summary["errors"])})
    print(json.dumps(summary, indent=2, ensure_ascii=False))


def _index_status(args: argparse.Namespace) -> None:
    """Vérifie fichier par fichier que l'index est complet et cohérent (marqueur + nombre de points)."""
    from collections import Counter

    from .indexation.index import VectorIndex
    from .indexation.pipeline import priority
    from .ingestion.inventory import load_inventory
    from .storage import completed_documents, file_signature

    inventory, index = load_inventory(), VectorIndex()
    completed = completed_documents(index.text_collection)
    points = Counter()
    offset = None
    if index.client.collection_exists(index.text_collection):
        while True:
            batch, offset = index.client.scroll(index.text_collection, limit=2000, offset=offset,
                                                with_payload=["document_id"])
            points.update(p.payload["document_id"] for p in batch)
            if offset is None:
                break
    status: dict[str, list[str]] = {"complet": [], "à indexer": [], "partiel (sera refait)": [],
                                    "incohérent (sera refait)": [], "modifié (sera refait)": []}
    by_group: dict[str, Counter] = {}
    for path in sorted(inventory.iter_files(), key=priority):
        meta, rel = inventory.meta_for(path), inventory.relative(path)
        row = completed.get(meta.document_id)
        if row is None:
            state = "partiel (sera refait)" if points[meta.document_id] else "à indexer"
        elif row.file_signature != file_signature(path):
            state = "modifié (sera refait)"
        elif points[meta.document_id] != row.text_points:
            state = "incohérent (sera refait)"
        else:
            state = "complet"
        status[state].append(rel)
        group = "/".join(rel.split("/")[:2])
        by_group.setdefault(group, Counter())[state] += 1
    print(f"Collection : {index.text_collection} | chunks textuels : {sum(points.values())}\n")
    print(f"{'Dossier':<28} {'complets':>9} {'à faire':>8}")
    for group, counter in by_group.items():
        print(f"{group:<28} {counter['complet']:>9} {sum(counter.values()) - counter['complet']:>8}")
    total = sum(len(v) for v in status.values())
    print(f"\nTOTAL : {len(status['complet'])}/{total} fichiers complets")
    for state, files in status.items():
        if state != "complet" and files and state != "à indexer":
            print(f"\n{state} : {len(files)}")
            for rel in files[:20]:
                print("   ", rel)


def _adopt_legacy(args: argparse.Namespace) -> None:
    """Pose un marqueur sur les documents indexés AVANT l'existence des marqueurs.

    Critère strict : ligne SQL `documents` écrite (seulement après tous les upserts) depuis --since,
    et des points présents dans la collection du modèle courant. Les autres seront réindexés.
    """
    from sqlalchemy.orm import Session

    from .indexation.index import VectorIndex
    from .ingestion.inventory import load_inventory
    from .storage import DocumentRow, completed_documents, file_signature, get_engine, mark_indexed

    since = datetime.fromisoformat(args.since).replace(tzinfo=UTC)
    inventory, index = load_inventory(), VectorIndex()
    completed = completed_documents(index.text_collection)
    adopted, rejected = [], []
    with Session(get_engine()) as session:
        rows = {r.document_id: r for r in session.query(DocumentRow)}
    from qdrant_client import models

    for path in inventory.iter_files():
        meta = inventory.meta_for(path)
        row = rows.get(meta.document_id)
        if meta.document_id in completed or row is None:
            continue
        indexed_at = row.indexed_at if row.indexed_at.tzinfo else row.indexed_at.replace(tzinfo=UTC)
        flt = models.Filter(must=[models.FieldCondition(key="document_id",
                                                        match=models.MatchValue(value=meta.document_id))])
        count = index.client.count(index.text_collection, count_filter=flt, exact=True).count
        if indexed_at >= since and count > 0:
            image_count = index.client.count(index.image_collection, count_filter=flt, exact=True).count \
                if index.client.collection_exists(index.image_collection) else 0
            mark_indexed(meta.document_id, index.text_collection, file_signature(path), count, image_count)
            adopted.append(meta.document_id)
        else:
            rejected.append(meta.document_id)
    print(f"Adoptés (complets) : {len(adopted)} | rejetés (seront réindexés) : {len(rejected)}")
    for document_id in rejected:
        print("   rejeté :", document_id)


def _extract(args: argparse.Namespace) -> None:
    """Teste l'extraction (texte, tableaux, figures, OCR) sur un fichier, sans toucher à l'index."""
    import os
    import time
    from collections import Counter

    out = Path(args.out).resolve()
    os.environ["MAINTIDOC_DATA_DIR"] = str(out)  # images extraites écrites dans <out>/assets
    from .config import get_settings, reset_settings_cache

    reset_settings_cache()
    settings = get_settings()
    settings.transcribe_videos = not args.no_transcription
    from .ingestion.extractors import extract
    from .ingestion.inventory import Inventory
    from .ingestion.ocr import ocr_available

    path = Path(args.file).resolve()
    inventory = Inventory(Path(get_settings().corpus_dir), Path(get_settings().inventory_file))
    meta = inventory.meta_for(path)
    started = time.time()
    elements = list(extract(path, meta))
    duration = time.time() - started

    print(f"Fichier      : {meta.fichier}\nDocument     : {meta.document_id} – {meta.titre}")
    print(f"Équipements  : {', '.join(meta.equipement_ids) or '—'} | groupes : {', '.join(meta.groupes)}")
    print(f"OCR actif    : {ocr_available()} | durée : {duration:.1f} s | éléments : {len(elements)}")
    print("Par type     :", dict(Counter(str(e.element_type) for e in elements)), "\n")
    for el in elements[: args.show]:
        where = f"p.{el.page}" if el.page else f"t={el.start_s}s"
        image = f"  🖼  {out / 'assets' / el.asset_key}" if el.asset_key else ""
        print(f"── {el.element_id}  [{el.element_type}, {where}, langue={el.lang or '?'}, {len(el.text)} car.]{image}")
        print("   " + (el.text[:400].replace("\n", "\n   ") or "(aucun texte)") + ("…" if len(el.text) > 400 else ""))
    report = out / f"extraction_{meta.document_id}.json"
    report.write_text(json.dumps([e.model_dump() for e in elements], indent=2, ensure_ascii=False), encoding="utf-8")
    print(f"\nRapport complet : {report}\nImages extraites : {out / 'assets' / meta.document_id}")


def _ask(args: argparse.Namespace) -> None:
    from .agent.service import MaintiDocService
    from .security import get_user

    user = get_user(args.user)
    if user is None:
        sys.exit(f"Utilisateur inconnu : {args.user}")
    image = Path(args.image).read_bytes() if args.image else None
    service = MaintiDocService()
    response = service.ask(user, args.question, image)
    if args.approve and response.status == "awaiting_approval":
        response = service.decide(user, response.thread_id, "approve")
    print(response.model_dump_json(indent=2, exclude={"claims"} if not args.verbose else None))


def main(argv: list[str] | None = None) -> None:
    sys.stdout.reconfigure(encoding="utf-8")  # type: ignore[attr-defined]
    parser = argparse.ArgumentParser(prog="maintidoc", description="MAINTiDOC – outils en ligne de commande")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="command", required=True)

    index = sub.add_parser("index", help="Indexer le corpus (ou une sélection de fichiers)")
    index.add_argument("paths", nargs="*", help="fichiers à indexer (défaut : tout le corpus)")
    index.add_argument("--only", nargs="*", help="sous-chaînes de chemin à retenir")
    index.add_argument("--limit", type=int)
    index.add_argument("--no-transcription", action="store_true")
    index.add_argument("--no-tables", action="store_true")
    index.add_argument("--resume", action="store_true", help="ignorer les fichiers déjà présents dans l'index")
    index.set_defaults(func=_index)

    st = sub.add_parser("index-status", help="Vérifier que chaque fichier du corpus est complètement indexé")
    st.set_defaults(func=_index_status)
    adopt = sub.add_parser("adopt-legacy", help="Marquer comme complets les documents indexés avant les marqueurs")
    adopt.add_argument("--since", required=True, help="date ISO (UTC) de création de la collection courante")
    adopt.set_defaults(func=_adopt_legacy)

    ext = sub.add_parser("extract", help="Tester l'extraction texte/image d'un fichier (sans indexer)")
    ext.add_argument("file")
    ext.add_argument("--out", default="extraction_test", help="dossier de sortie (JSON + images)")
    ext.add_argument("--show", type=int, default=12, help="nombre d'éléments affichés")
    ext.add_argument("--no-transcription", action="store_true")
    ext.set_defaults(func=_extract)

    ask = sub.add_parser("ask", help="Poser une question (sans passer par l'API)")
    ask.add_argument("question")
    ask.add_argument("--user", default="tech_vent")
    ask.add_argument("--image")
    ask.add_argument("--approve", action="store_true", help="approuver le brouillon tel quel (démo)")
    ask.set_defaults(func=_ask)

    mcp = sub.add_parser("mcp-server", help="Lancer le serveur MCP (HTTP streamable, port 8765)")
    mcp.set_defaults(func=lambda _: __import__("maintidoc.mcp_server.server", fromlist=["main"]).main())

    pwd = sub.add_parser("hash-password", help="Calculer le hash PBKDF2 d'un mot de passe")
    pwd.add_argument("password")
    pwd.set_defaults(func=lambda a: print(__import__("maintidoc.security", fromlist=["x"]).hash_password(a.password)))

    args = parser.parse_args(argv)
    logging.basicConfig(level=logging.INFO if args.verbose else logging.WARNING,
                        format="%(asctime)s %(levelname)s %(name)s: %(message)s")
    args.func(args)


if __name__ == "__main__":
    main()
