"""Assemble eval/benchmark_outils.csv (format des consignes) à partir des synthèses des trois benchmarks.

    python eval/benchmarks/construire_benchmark_outils.py

Colonnes : composant, option, qualite, temps, memoire, licence, decision, justification.
Les décisions sont celles de l'équipe (ci-dessous), les mesures viennent des fichiers synthese_*.csv.
"""

from __future__ import annotations

import csv
from pathlib import Path

HERE = Path(__file__).resolve().parent
SORTIE = HERE.parent / "benchmark_outils.csv"

DECISIONS = {
    # extraction PDF (outil imposé : PyMuPDF ; benchmark complémentaire)
    "pymupdf_maintidoc": ("Retenu", "Outil imposé ; meilleur sur les tableaux, local, 1,7 x plus rapide que LlamaParse"),
    "llamaparse": ("Écarté", "Meilleure qualité (+0,07) mais service cloud : envoi des documents, crédits par page"),
    "llamaparse_agentic": ("Écarté", "Même qualité que cost_effective, plus lent et plus coûteux en crédits"),
    "pymupdf4llm": ("Écarté", "Plante sur une page du guide Astral ; tableaux et figures moins bien restitués"),
    "llamaindex_pdfreader": ("Écarté", "Ni tableaux ni images (pypdf, texte brut)"),
    # OCR
    "tesseract": ("Retenu", "Meilleur sur les pages droites, 5 à 25 x plus rapide, 154 Mo"),
    "easyocr": ("Écarté", "Qualité proche mais 310 s pour 5 pages et 3,7 Go de mémoire"),
    "rapidocr": ("Écarté", "Lit la page pivotée mais perd accents et espaces du français"),
}


def lire(nom: str) -> list[dict]:
    path = HERE / nom
    return list(csv.DictReader(path.open(encoding="utf-8"))) if path.exists() else []


def main(decisions_clip: dict[str, tuple[str, str]] | None = None) -> None:
    lignes = []
    for r in lire("synthese_extraction_pdf.csv"):
        decision, raison = DECISIONS.get(r["outil"], ("?", ""))
        lignes.append({
            "composant": "Extraction des PDF (benchmark complémentaire)", "option": f"{r['outil']} {r['version']}",
            "qualite": f"score global {float(r['qualite_globale']):.2f} sur 8 pages annotées (texte {r['phrases']}, "
                       f"listes {r['listes']}, tableaux {r['tableaux']}, figures {r['figures']})",
            "temps": f"{r['duree_totale_s']} s pour 8 pages", "memoire": f"{r['memoire_max_mo']} Mo",
            "licence": r["licence"], "decision": decision, "justification": raison})
    for r in lire("synthese_ocr.csv"):
        decision, raison = DECISIONS.get(r["outil"], ("?", ""))
        lignes.append({
            "composant": "OCR", "option": f"{r['outil']} {r['version']}",
            "qualite": f"similarité {r['similarite_moyenne']}/100, {float(r['lignes_retrouvees']):.0%} des lignes "
                       f"retrouvées (5 pages scannées)",
            "temps": f"{r['duree_pages_s']} s pour 5 pages (+{r['chargement_s']} s de chargement)",
            "memoire": f"{r['memoire_max_mo']} Mo", "licence": r["licence"], "decision": decision,
            "justification": raison})
    for r in lire("synthese_clip.csv"):
        decision, raison = (decisions_clip or {}).get(r["modele"], ("?", ""))
        lignes.append({
            "composant": "Encodeur texte-image", "option": r["identifiant"],
            "qualite": f"{r['figures_attendues_top5']} figures attendues dans le top 5 ; précision@5 équipement "
                       f"{r['t1_precision@5_equipement']}",
            "temps": f"{float(r['encodage_galerie_s']):.0f} s pour {r['n_galerie']} images",
            "memoire": f"{int(r['memoire_max_mo']) / 1024:.1f} Go", "licence": r["licence"], "decision": decision,
            "justification": raison})
    with SORTIE.open("w", newline="", encoding="utf-8") as handle:
        writer = csv.DictWriter(handle, fieldnames=list(lignes[0]))
        writer.writeheader()
        writer.writerows(lignes)
    print(f"{len(lignes)} lignes -> {SORTIE}")


DECISIONS_CLIP = {
    "clip_b32_multilingue": ("Écarté (utilisé au L2)", "Index du L2 construit avant le benchmark ; précision@5 de "
                             "0,14 seulement sur les questions FR ; remplacé en semaine 3"),
    "siglip_multilingue": ("Retenu", "Précision@5 0,82 ; 5/13 figures en top 10 ; encodage 3,5 x plus lent "
                           "(une seule fois), mémoire équivalente"),
    "clip_b32_anglais": ("Témoin", "Mesure l'apport du texte multilingue ; non candidat"),
}

if __name__ == "__main__":
    main(DECISIONS_CLIP)
