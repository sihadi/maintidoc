"""Constitution du jeu (question, passage pertinent, négatif difficile) pour le reranker (§5).

    python finetuning/build_dataset.py --target 1200 --generator heuristic
    python finetuning/build_dataset.py --target 1200 --generator vlm      # questions rédigées par le VLM

* Négatif difficile : passage le plus proche (BGE-M3) appartenant à un AUTRE équipement, ou à
  défaut au même équipement mais dans un autre document (ex. alarme de température SenTec vs
  voyant similaire d'un autre appareil).
* Séparation train / validation / test PAR DOCUMENT (aucun document partagé entre ensembles).
* Chaque exemple porte ``verified: false`` : l'équipe relit et valide un échantillon avant usage
  (colonne ``verified`` mise à true), conformément au sujet (« exemples vérifiés »).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import random
import re
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pydantic import BaseModel  # noqa: E402
from qdrant_client import models  # noqa: E402

from maintidoc.config import get_settings  # noqa: E402
from maintidoc.equipment import label  # noqa: E402
from maintidoc.indexation.pipeline import embedding_text  # noqa: E402
from maintidoc.indexation.encoders import get_text_encoder  # noqa: E402
from maintidoc.indexation.index import VectorIndex  # noqa: E402
from maintidoc.schemas import Element  # noqa: E402

KEYWORDS = re.compile(r"alarm|erreur|error|remplac|replace|nettoy|clean|filtre|filter|batter|capteur|sensor|calibr|"
                      r"membran|test|fuite|leak|pression|pressure|circuit|message|voyant|indicator|maintenance",
                      re.IGNORECASE)
TEMPLATES = ["Sur le {eq}, {s} ?", "{eq} : que faire concernant « {s} » ?", "Que dit la documentation du {eq} sur : {s} ?",
             "Procédure {eq} – {s} ?"]


class GeneratedQuestion(BaseModel):
    question: str
    answerable: bool = True


def split_of(document_id: str) -> str:
    bucket = int(hashlib.sha256(document_id.encode()).hexdigest(), 16) % 100
    return "train" if bucket < 70 else ("val" if bucket < 85 else "test")


def heuristic_question(element: Element, rng: random.Random) -> str | None:
    sentences = [s.strip(" -•\n") for s in re.split(r"(?<=[.!?:])\s+|\n", element.text)
                 if 25 <= len(s.strip()) <= 160 and KEYWORDS.search(s)]
    if not sentences:
        return None
    sentence = rng.choice(sentences).rstrip(".:;")
    eq = label(element.equipement_ids[0]) if element.equipement_ids else "l'équipement"
    return rng.choice(TEMPLATES).format(eq=eq, s=sentence[0].lower() + sentence[1:])


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--target", type=int, default=1200)
    parser.add_argument("--generator", choices=["heuristic", "vlm"], default="heuristic")
    parser.add_argument("--seed", type=int, default=13)
    args = parser.parse_args()
    sys.stdout.reconfigure(encoding="utf-8")
    rng = random.Random(args.seed)

    index, encoder = VectorIndex(), get_text_encoder()
    flt = models.Filter(must=[models.FieldCondition(key="element_type", match=models.MatchAny(any=["text", "table"]))],
                        must_not=[models.FieldCondition(key="usage_test",
                                                        match=models.MatchAny(any=["injection", "contradictoire"]))])
    elements: list[Element] = []
    offset = None
    while True:
        points, offset = index.client.scroll(index.text_collection, scroll_filter=flt, limit=512, offset=offset,
                                             with_payload=True)
        elements += [Element(**p.payload) for p in points]
        if offset is None:
            break
    elements = [e for e in elements if len(e.text) >= 200 and e.equipement_ids and KEYWORDS.search(e.text)]
    rng.shuffle(elements)
    print(f"{len(elements)} passages candidats", flush=True)

    vlm = prompt = None
    if args.generator == "vlm":
        from maintidoc.generation.prompts import load_prompt
        from maintidoc.generation.vlm import get_vlm, parse_json

        vlm, prompt = get_vlm(), load_prompt("question_gen")

    out = {"train": [], "val": [], "test": []}
    for element in elements:
        if sum(map(len, out.values())) >= args.target:
            break
        if args.generator == "vlm":
            system, user = prompt.render(equipment=label(element.equipement_ids[0]), passage=element.text[:1500])
            try:
                generated = parse_json(vlm.complete(system, user, schema=GeneratedQuestion), GeneratedQuestion)
            except Exception:  # noqa: BLE001
                continue
            question = generated.question if generated.answerable else None
        else:
            question = heuristic_question(element, rng)
        if not question:
            continue
        vector = encoder.encode([question])[0].tolist()
        other_eq = models.Filter(must_not=[
            models.FieldCondition(key="equipement_ids", match=models.MatchAny(any=element.equipement_ids)),
            models.FieldCondition(key="usage_test", match=models.MatchAny(any=["injection"]))])
        same_eq_other_doc = models.Filter(must_not=[
            models.FieldCondition(key="document_id", match=models.MatchValue(value=element.document_id))])
        negative = None
        for candidate_filter in (other_eq, same_eq_other_doc):
            hits = index.search(index.text_collection, vector, candidate_filter, 5)
            negative = next((h for h, _ in hits if h.element_type in ("text", "table")), None)
            if negative:
                break
        if negative is None:
            continue
        out[split_of(element.document_id)].append({
            "query": question, "positive": embedding_text(element)[:1500], "negative": embedding_text(negative)[:1500],
            "positive_id": element.element_id, "negative_id": negative.element_id,
            "document_id": element.document_id, "equipment": element.equipement_ids,
            "negative_equipment": negative.equipement_ids, "generator": args.generator, "verified": False,
        })
    target_dir = get_settings().data_dir / "finetune"
    target_dir.mkdir(parents=True, exist_ok=True)
    for split, rows in out.items():
        (target_dir / f"{split}.jsonl").write_text("\n".join(json.dumps(r, ensure_ascii=False) for r in rows) + "\n",
                                                   encoding="utf-8")
    docs = {s: len({r["document_id"] for r in rows}) for s, rows in out.items()}
    print(json.dumps({"examples": {s: len(r) for s, r in out.items()}, "documents": docs,
                      "dir": str(target_dir)}, ensure_ascii=False))


if __name__ == "__main__":
    main()
