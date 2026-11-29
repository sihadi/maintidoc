"""Comparaison sans reranker / reranker d'origine / reranker adapté sur l'ensemble de TEST (§5, §10).

    python eval/eval_retrieval.py --modes none base adapted

Pour chaque question de test, les candidats sont produits par la recherche réelle (canaux
dense + équipement + lexical, fusion RRF), puis reclassés selon le mode. Un candidat est
pertinent s'il est le passage positif ou s'il provient de la même page du même document.
Métriques : Recall@5, nDCG@5, MRR@10.
"""

from __future__ import annotations

import argparse
import json
import math
import sys
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from maintidoc.config import get_settings  # noqa: E402
from maintidoc.indexation import encoders  # noqa: E402
from maintidoc.recherche.retriever import MultimodalRetriever, rerank_text  # noqa: E402
from maintidoc.security import get_user  # noqa: E402
from maintidoc.tracking import log_run  # noqa: E402


def page_key(element_id: str) -> str:
    return ":".join(element_id.split(":")[:2])


def metrics(ranked: list[str], positive: str) -> dict[str, float]:
    relevant = [page_key(e) == page_key(positive) for e in ranked]
    recall5 = float(any(relevant[:5]))
    dcg = sum(1 / math.log2(i + 2) for i, r in enumerate(relevant[:5]) if r)
    ndcg5 = dcg / 1.0 if dcg else 0.0  # un seul document pertinent attendu : IDCG = 1
    mrr = next((1 / (i + 1) for i, r in enumerate(relevant[:10]) if r), 0.0)
    return {"recall@5": recall5, "ndcg@5": min(ndcg5, 1.0), "mrr@10": mrr}


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--modes", nargs="*", default=["none", "base", "adapted"])
    parser.add_argument("--split", default="test")
    parser.add_argument("--limit", type=int)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    settings = get_settings()
    rows = [json.loads(line) for line in (settings.data_dir / "finetune" / f"{args.split}.jsonl")
            .read_text(encoding="utf-8").splitlines() if line.strip()]
    rows = rows[: args.limit] if args.limit else rows
    user = get_user("resp_maint")
    retriever = MultimodalRetriever(reranker=None)

    candidates = []
    for row in rows:
        result = retriever.search(row["query"], user, top_k=30)
        candidates.append([ev.element for ev in result.evidence])

    report: dict[str, dict] = {}
    for mode in args.modes:
        try:
            reranker = encoders.get_reranker(mode)
        except FileNotFoundError as error:
            print(f"Mode {mode} ignoré : {error}")
            continue
        totals = {"recall@5": 0.0, "ndcg@5": 0.0, "mrr@10": 0.0}
        for row, elements in zip(rows, candidates, strict=True):
            ranked = elements
            if reranker is not None and elements:
                scores = reranker.score(row["query"], [rerank_text(e) for e in elements])
                ranked = [e for _, e in sorted(zip(scores, elements, strict=True), key=lambda p: p[0], reverse=True)]
            for key, value in metrics([e.element_id for e in ranked], row["positive_id"]).items():
                totals[key] += value
        report[mode] = {k: round(v / max(len(rows), 1), 4) for k, v in totals.items()}
        print(mode, report[mode], flush=True)

    out = ROOT / "eval" / "results"
    out.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(UTC).strftime("%Y%m%dT%H%M%S")
    (out / f"retrieval_{stamp}.json").write_text(json.dumps({"split": args.split, "n": len(rows), "results": report},
                                                            indent=2), encoding="utf-8")
    for mode, values in report.items():
        log_run("retrieval_eval", metrics=values, params={"reranker_mode": mode, "n": len(rows)})
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    main()
