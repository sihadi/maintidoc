"""Construit les PDF du livrable (rapport, veille) à partir des sources Markdown versionnées.

    pip install markdown
    python docs/rapport/construire_pdf.py

Markdown -> HTML (feuille de style d'impression A4) -> PDF via Microsoft Edge / Chrome en mode headless.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
from pathlib import Path

import markdown

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "rapport" / "pdf"
EQUIPE = "LASRI-OUALI-SIHADI"
DOCUMENTS = [
    (ROOT / "docs" / "rapport" / "rapport_L2.md", f"L2_MaintiDoc_{EQUIPE}_Rapport"),
    (ROOT / "docs" / "veille" / "veille_rag.md", f"L2_MaintiDoc_{EQUIPE}_Veille"),
]
CSS = """
@page { size: A4; margin: 17mm 16mm 17mm 16mm; }
body { font-family: "Segoe UI", Calibri, Arial, sans-serif; font-size: 10.2pt; line-height: 1.42; color: #1d2330; }
h1 { font-size: 19pt; color: #17365d; margin: 0 0 4pt; }
h2 { font-size: 13.5pt; color: #17365d; border-bottom: 1.5px solid #c9d3e3; padding-bottom: 2pt; margin: 15pt 0 6pt;
     break-after: avoid; }
h3 { font-size: 11pt; color: #24497a; margin: 10pt 0 4pt; break-after: avoid; }
p, li { text-align: justify; }
table { border-collapse: collapse; width: 100%; margin: 6pt 0 9pt; font-size: 8.6pt; break-inside: auto; }
th { background: #e6ecf5; color: #17365d; text-align: left; }
th, td { border: 1px solid #c3ccd9; padding: 3pt 5pt; vertical-align: top; }
tr { break-inside: avoid; }
code { font-family: Consolas, monospace; font-size: 8.8pt; background: #f2f4f8; padding: 0 2px; }
pre { background: #f2f4f8; padding: 6pt; font-size: 8.2pt; white-space: pre-wrap; break-inside: avoid; }
pre code { background: none; }
img { max-width: 100%; display: block; margin: 6pt auto; border: 1px solid #c3ccd9; break-inside: avoid; }
figure, .capture { break-inside: avoid; }
em.legende, .legende { display: block; text-align: center; font-size: 8.6pt; color: #4a5568; }
blockquote { border-left: 3px solid #9fb3d1; margin: 6pt 0; padding: 2pt 8pt; color: #33415c; background: #f6f8fb; }
.saut { break-before: page; }
"""


def navigateur() -> str:
    for candidate in (r"C:\Program Files (x86)\Microsoft\Edge\Application\msedge.exe",
                      r"C:\Program Files\Microsoft\Edge\Application\msedge.exe",
                      shutil.which("msedge"), shutil.which("google-chrome"), shutil.which("chromium")):
        if candidate and Path(candidate).exists():
            return candidate
    sys.exit("Edge ou Chrome introuvable pour l'export PDF.")


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    browser = navigateur()
    for source, name in DOCUMENTS:
        if not source.exists():
            continue
        body = markdown.markdown(source.read_text(encoding="utf-8"), extensions=["tables", "fenced_code", "attr_list"])
        html = OUT / f"{name}.html"
        html.write_text(f"<!doctype html><html lang='fr'><head><meta charset='utf-8'><title>{name}</title>"
                        f"<base href='{source.parent.as_uri()}/'><style>{CSS}</style></head><body>{body}</body></html>",
                        encoding="utf-8")
        pdf = OUT / f"{name}.pdf"
        subprocess.run([browser, "--headless=new", "--disable-gpu", "--no-pdf-header-footer",
                        f"--print-to-pdf={pdf}", html.as_uri()], check=True, capture_output=True, timeout=180)
        print(pdf)


if __name__ == "__main__":
    main()
