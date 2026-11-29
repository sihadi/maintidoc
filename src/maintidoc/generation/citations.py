"""Construction du contexte et vérification des citations (§4.2, §7).

Le modèle ne cite que des identifiants d'extraits ``E{n}`` ; la correspondance vers
(document_id, page, element_id) est faite ici. Il est donc impossible de citer une page
qui n'a pas été réellement récupérée.
"""

from __future__ import annotations

import re
import unicodedata

from ..schemas import Citation, Claim, Evidence, format_timestamp
from ..security import sanitize_untrusted

_NUMBER = re.compile(r"\d+(?:[.,]\d+)?")
_WORD = re.compile(r"[a-zà-ÿ0-9]{4,}", re.IGNORECASE)
_STOP = {"dans", "pour", "avec", "cette", "être", "sont", "doit", "peut", "vous", "votre", "avant", "après",
         "with", "that", "this", "from", "your", "have", "must", "when", "should", "selon", "entre", "aussi"}


def build_context(evidence: list[Evidence], max_chars: int) -> str:
    """Contexte délimité : chaque extrait est une donnée non fiable, nettoyée des injections."""
    blocks, used = [], 0
    for i, ev in enumerate(evidence, start=1):
        el = ev.element
        clean, suspicious = sanitize_untrusted(el.text)
        ev.suspicious = suspicious
        ev.sanitized_text = clean
        where = f"page {el.page}" if el.page else (f"temps {format_timestamp(el.start_s)}" if el.start_s is not None
                                                   else "")
        attrs = (f'id="E{i}" document="{el.document_id}" version="{el.version}" {where} '
                 f'equipements="{",".join(el.equipement_ids)}" type="{el.element_type}" langue="{el.lang}"')
        budget = max(300, min(1800, max_chars - used))
        block = f"<document {attrs}>\n{clean[:budget]}\n</document>"
        used += len(block)
        blocks.append(block)
        if used >= max_chars:
            break
    return "\n\n".join(blocks) if blocks else "(aucun extrait autorisé)"


def evidence_index(evidence: list[Evidence]) -> dict[str, Evidence]:
    return {f"E{i}": ev for i, ev in enumerate(evidence, start=1)}


def to_citation(ev: Evidence) -> Citation:
    el = ev.element
    return Citation(document_id=el.document_id, page=el.page, element_id=el.element_id,
                    timestamp=format_timestamp(el.start_s) if el.start_s is not None else None,
                    title=el.title, asset_key=el.asset_key)


def _norm(text: str) -> str:
    return unicodedata.normalize("NFKD", text.lower()).encode("ascii", "ignore").decode()


def lexical_support(claim: str, sources: list[str]) -> bool:
    """Contrôle déterministe : les nombres de l'affirmation figurent dans la source,
    et une part minimale du vocabulaire significatif est partagée.

    Volontairement tolérant au vocabulaire (traduction EN→FR), strict sur les valeurs chiffrées.
    """
    source = _norm(" ".join(sources))
    claim_n = _norm(claim)
    numbers = {n.replace(",", ".") for n in _NUMBER.findall(claim_n)}
    source_numbers = {n.replace(",", ".") for n in _NUMBER.findall(source)}
    if numbers - source_numbers:
        return False
    words = {w for w in _WORD.findall(claim_n) if w not in _STOP}
    if not words:
        return True
    shared = sum(1 for w in words if w in source or w[:5] in source)
    return shared / len(words) >= 0.25 or bool(numbers and not numbers - source_numbers)


def verify_claims(claims: list[Claim], evidence: list[Evidence]) -> tuple[list[Claim], list[Citation], list[str]]:
    """Retire les références inventées, marque le soutien, renvoie les citations réellement utilisées."""
    index = evidence_index(evidence)
    problems: list[str] = []
    citations: dict[str, Citation] = {}
    for claim in claims:
        valid = [e for e in claim.evidence if e in index]
        if len(valid) != len(claim.evidence):
            problems.append(f"Référence inexistante retirée : {sorted(set(claim.evidence) - set(valid))}")
        claim.evidence = valid
        if claim.kind != "source":
            claim.supported = None
            continue
        if not valid:
            claim.supported = False
            claim.kind = "hypothesis"
            problems.append(f"Affirmation sans source requalifiée en hypothèse : « {claim.text[:80]} »")
            continue
        texts = [index[e].sanitized_text or index[e].element.text for e in valid]
        claim.supported = lexical_support(claim.text, texts)
        if claim.supported:
            for e in valid:
                citation = to_citation(index[e])
                citations[citation.element_id] = citation
        else:
            problems.append(f"Affirmation insuffisamment soutenue par {', '.join(valid)} : « {claim.text[:80]} »")
    return claims, list(citations.values()), problems


def citations_in_answer(answer: str, evidence: list[Evidence]) -> list[Citation]:
    index = evidence_index(evidence)
    seen = dict.fromkeys(re.findall(r"\bE\d+\b", answer))
    return [to_citation(index[e]) for e in seen if e in index]
