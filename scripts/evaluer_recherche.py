"""Première évaluation de la recherche (livrable 2, §2.5) + bonus Recall@5 / MRR@10.

    python scripts/evaluer_recherche.py                                   # texte vs texte_images
    python scripts/evaluer_recherche.py --configurations texte texte_images avancee
    python scripts/evaluer_recherche.py --depuis-classements              # recalcule sans relancer la recherche

Pour chaque question de eval/questions_test.csv et chaque configuration :
  * trouve_top5      : un élément attendu (document_id + page) figure dans les 5 premiers résultats ;
  * rang_premier_bon : rang du premier élément attendu dans les 10 premiers (vide sinon) ;
  * questions « acces » : réussite si AUCUN résultat n'appartient à un document hors des groupes de
    l'utilisateur (vérifié contre inventaire.csv, indépendamment du filtre de l'index).

Métriques (questions hors « acces ») :
  * Recall@5 = part des questions dont un élément attendu est dans le top 5 ;
  * MRR@10   = moyenne de 1 / rang du premier bon résultat (0 s'il est absent des 10 premiers).

Deux vérités terrain sont mesurées :
  * « strict » : uniquement elements_attendus de questions_test.csv (rédigés avant toute recherche) ;
  * « pool »   : + pages jugées pertinentes après lecture (eval/jugements_pool.csv), selon la méthode
                 du pooling (TREC) : les mêmes procédures existent dans plusieurs versions / langues.

Sorties : eval/resultats/resultats_evaluation.csv, metriques_recherche.json, classements.json.
"""

from __future__ import annotations

import argparse
import csv
import json
import logging
import re
import sys
from collections import defaultdict
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))
sys.stdout.reconfigure(encoding="utf-8")  # console Windows (cp1252)

_ATTENDU = re.compile(r"^\s*(?P<doc>[\w\-]+)\s+p\.(?P<page>\d+)\s*$")


def parse_attendus(value: str) -> list[tuple[str, int]]:
    return [(m["doc"], int(m["page"])) for part in value.split(";") if (m := _ATTENDU.match(part))]


def recall_at_k(ranks: list[int | None], k: int = 5) -> float:
    return sum(r is not None and r <= k for r in ranks) / len(ranks) if ranks else 0.0


def mrr_at_k(ranks: list[int | None], k: int = 10) -> float:
    return sum(1 / r if r is not None and r <= k else 0.0 for r in ranks) / len(ranks) if ranks else 0.0


def premier_rang(top: list[dict], attendus: set[tuple[str, int]]) -> int | None:
    return next((i for i, r in enumerate(top, start=1) if (r["document_id"], r["page"]) in attendus), None)


def executer(questions: list[dict], questions_dir: Path, configurations: list[str]) -> dict:
    from maintidoc.acces import get_user
    from maintidoc.recherche.recherche import rechercher

    classements: dict[str, dict] = {}
    for configuration in configurations:
        classements[configuration] = {}
        for q in questions:
            user = get_user(q["utilisateur"])
            photo = (questions_dir / q["photo"]).read_bytes() if q["photo"].strip() else None
            reponse = rechercher(q["question"], user, photo=photo, configuration=configuration, top_k=10)
            classements[configuration][q["question_id"]] = {
                "duree_ms": reponse.duree_ms,
                "resultats": [{"document_id": r.document_id, "page": r.page, "reference": r.reference,
                               "type": r.type_element, "score": r.score} for r in reponse.resultats]}
            print(f"[{configuration}] {q['question_id']} {[r.reference for r in reponse.resultats[:3]]}", flush=True)
    return classements


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    parser.add_argument("--questions", default=str(ROOT / "eval" / "questions_test.csv"))
    parser.add_argument("--configurations", nargs="+", default=["texte", "texte_images"])
    parser.add_argument("--sortie", default=str(ROOT / "eval" / "resultats"))
    parser.add_argument("--pool", default=str(ROOT / "eval" / "jugements_pool.csv"))
    parser.add_argument("--depuis-classements", action="store_true",
                        help="recalcule les métriques à partir de classements.json (sans recherche)")
    args = parser.parse_args()
    logging.basicConfig(level=logging.WARNING)

    from maintidoc.acces import get_user
    from maintidoc.ingestion.inventory import load_inventory

    inventory = load_inventory()
    questions_path = Path(args.questions)
    questions = list(csv.DictReader(questions_path.open(encoding="utf-8-sig")))
    pool: dict[str, set[tuple[str, int]]] = defaultdict(set)
    if Path(args.pool).exists():
        for row in csv.DictReader(Path(args.pool).open(encoding="utf-8-sig")):
            pool[row["question_id"]].add((row["document_id"], int(row["page"])))
    out_dir = Path(args.sortie)
    out_dir.mkdir(parents=True, exist_ok=True)
    classements_path = out_dir / "classements.json"

    # 1) Classements : recherche réelle, ou relecture d'une exécution précédente.
    if args.depuis_classements:
        classements = json.loads(classements_path.read_text(encoding="utf-8"))
    else:
        classements = executer(questions, questions_path.parent, args.configurations)
        classements_path.write_text(json.dumps(classements, indent=1, ensure_ascii=False), encoding="utf-8")

    # 2) Notation.
    lignes, acces_ok, durees = [], defaultdict(list), defaultdict(list)
    rangs: dict[str, dict[str, list]] = {"strict": defaultdict(list), "pool": defaultdict(list)}
    par_type: dict[str, dict[str, list]] = defaultdict(lambda: defaultdict(list))
    for configuration, runs in classements.items():
        for q in questions:
            user = get_user(q["utilisateur"])
            run = runs[q["question_id"]]
            top = run["resultats"]
            durees[configuration].append(run["duree_ms"])
            ligne = {"question_id": q["question_id"], "type_question": q["type_question"],
                     "utilisateur": q["utilisateur"], "photo": "oui" if q["photo"].strip() else "non",
                     "configuration": configuration, "elements_attendus": q["elements_attendus"],
                     "top5": " | ".join(r["reference"] for r in top[:5]), "duree_ms": run["duree_ms"]}
            if q["type_question"] == "acces":
                interdits = [r["document_id"] for r in top
                             if not set(user.groups) & set(inventory.by_id[r["document_id"]].groupes)]
                ok = not interdits
                acces_ok[configuration].append(ok)
                ligne |= {"trouve_top5": "acces_respecte" if ok else f"FUITE: {', '.join(interdits)}",
                          "rang_premier_bon": "", "reciprocal_rank": "", "trouve_top5_pool": "", "rang_pool": ""}
            else:
                attendus = set(parse_attendus(q["elements_attendus"]))
                rang = premier_rang(top, attendus)
                rang_p = premier_rang(top, attendus | pool[q["question_id"]])
                rangs["strict"][configuration].append(rang)
                rangs["pool"][configuration].append(rang_p)
                par_type[configuration][q["type_question"]].append(rang_p)
                ligne |= {"trouve_top5": "oui" if rang is not None and rang <= 5 else "non",
                          "rang_premier_bon": rang or "", "reciprocal_rank": round(1 / rang, 3) if rang else 0,
                          "trouve_top5_pool": "oui" if rang_p is not None and rang_p <= 5 else "non",
                          "rang_pool": rang_p or ""}
            lignes.append(ligne)

    with (out_dir / "resultats_evaluation.csv").open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lignes[0]))
        writer.writeheader()
        writer.writerows(lignes)

    metriques = {"date": datetime.now(UTC).isoformat(timespec="seconds"), "questions": len(questions),
                 "configurations": {}}
    for configuration in classements:
        strict, pooled = rangs["strict"][configuration], rangs["pool"][configuration]
        metriques["configurations"][configuration] = {
            "n_questions_evaluees": len(strict),
            "strict": {"top5_trouves": sum(x is not None and x <= 5 for x in strict),
                       "recall@5": round(recall_at_k(strict, 5), 3), "mrr@10": round(mrr_at_k(strict, 10), 3)},
            "pool": {"top5_trouves": sum(x is not None and x <= 5 for x in pooled),
                     "recall@5": round(recall_at_k(pooled, 5), 3), "mrr@10": round(mrr_at_k(pooled, 10), 3)},
            "acces_respecte": f"{sum(acces_ok[configuration])}/{len(acces_ok[configuration])}",
            "duree_moyenne_ms": round(sum(durees[configuration]) / len(durees[configuration])),
            "par_type_pool": {t: {"n": len(v), "recall@5": round(recall_at_k(v), 3), "mrr@10": round(mrr_at_k(v), 3)}
                              for t, v in sorted(par_type[configuration].items())},
        }
    (out_dir / "metriques_recherche.json").write_text(json.dumps(metriques, indent=2, ensure_ascii=False),
                                                      encoding="utf-8")
    for configuration, m in metriques["configurations"].items():
        print(f"{configuration:<13} strict R@5={m['strict']['recall@5']:.3f} MRR@10={m['strict']['mrr@10']:.3f} | "
              f"pool R@5={m['pool']['recall@5']:.3f} MRR@10={m['pool']['mrr@10']:.3f} | accès {m['acces_respecte']} "
              f"| {m['duree_moyenne_ms']} ms")


if __name__ == "__main__":
    main()
