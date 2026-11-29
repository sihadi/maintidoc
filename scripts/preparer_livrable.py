"""Construit le ZIP à déposer sur Classroom (livrable 2), avec les noms exacts des consignes.

    python scripts/preparer_livrable.py [--sortie ../Livrables]

L2_MaintiDoc_<EQUIPE>.zip
└── L2_MaintiDoc_<EQUIPE>/
    ├── L2_MaintiDoc_<EQUIPE>_Rapport.pdf
    ├── L2_MaintiDoc_<EQUIPE>_Veille.pdf
    ├── L2_MaintiDoc_<EQUIPE>_LienGitHub.txt      (ligne 1 : URL du dépôt, ligne 2 : tag)
    ├── README.md
    └── L2_MaintiDoc_<EQUIPE>_Resultats/
        ├── questions_test.csv · resultats_evaluation.csv · inventaire.csv · sources_veille.csv · benchmark_outils.csv
        └── captures/ recherche_texte.png · recherche_photo.png · acces_refuse.png
Le corpus n'est pas copié (il reste dans le dépôt GitHub).
"""

from __future__ import annotations

import argparse
import shutil
import sys
import zipfile
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
EQUIPE = "LASRI-OUALI-SIHADI"
DEPOT = "https://github.com/sihadi/maintidoc"
TAG = "v0.2-L2"
NOM = f"L2_MaintiDoc_{EQUIPE}"

FICHIERS = {
    f"{NOM}_Rapport.pdf": ROOT / "docs" / "rapport" / "pdf" / f"{NOM}_Rapport.pdf",
    f"{NOM}_Veille.pdf": ROOT / "docs" / "rapport" / "pdf" / f"{NOM}_Veille.pdf",
    "README.md": ROOT / "README.md",
    f"{NOM}_Resultats/questions_test.csv": ROOT / "eval" / "questions_test.csv",
    f"{NOM}_Resultats/resultats_evaluation.csv": ROOT / "eval" / "resultats" / "resultats_evaluation.csv",
    f"{NOM}_Resultats/inventaire.csv": ROOT / "corpus" / "inventaire.csv",
    f"{NOM}_Resultats/sources_veille.csv": ROOT / "docs" / "veille" / "sources_veille.csv",
    f"{NOM}_Resultats/benchmark_outils.csv": ROOT / "eval" / "benchmark_outils.csv",
    **{f"{NOM}_Resultats/captures/{n}": ROOT / "docs" / "rapport" / "captures" / n
       for n in ("recherche_texte.png", "recherche_photo.png", "acces_refuse.png")},
}
INTERDITS = ("LLAMA_CLOUD_API_KEY=llx", "MAINTIDOC_AUTH_SECRET=", "sk-", "llx-")


def main() -> None:
    sys.stdout.reconfigure(encoding="utf-8")
    parser = argparse.ArgumentParser()
    parser.add_argument("--sortie", default=str(ROOT.parent / "Livrables"))
    args = parser.parse_args()
    manquants = [str(src) for src in FICHIERS.values() if not src.exists()]
    if manquants:
        sys.exit("Fichiers manquants :\n  " + "\n  ".join(manquants))

    sortie = Path(args.sortie).resolve()
    dossier = sortie / NOM
    if dossier.exists():
        shutil.rmtree(dossier)
    for cible, source in FICHIERS.items():
        (dossier / cible).parent.mkdir(parents=True, exist_ok=True)
        shutil.copy2(source, dossier / cible)
    (dossier / f"{NOM}_LienGitHub.txt").write_text(f"{DEPOT}\n{TAG}\n", encoding="utf-8")

    # Aucun secret dans le livrable (contrôle des fichiers texte).
    for path in dossier.rglob("*"):
        if path.suffix in {".csv", ".md", ".txt"}:
            texte = path.read_text(encoding="utf-8", errors="ignore")
            if any(m in texte for m in INTERDITS[:1] + INTERDITS[3:]):
                sys.exit(f"Secret potentiel détecté dans {path}")

    archive = sortie / f"{NOM}.zip"
    with zipfile.ZipFile(archive, "w", zipfile.ZIP_DEFLATED) as zf:
        for path in sorted(dossier.rglob("*")):
            zf.write(path, path.relative_to(sortie).as_posix())
    print(f"ZIP : {archive}")
    for name in zipfile.ZipFile(archive).namelist():
        print("  ", name)


if __name__ == "__main__":
    main()
