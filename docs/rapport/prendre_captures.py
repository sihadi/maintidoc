"""Prend les 3 captures d'écran du livrable sur la page Streamlit « Recherche (L2) » (API et UI lancées).

    uvicorn maintidoc.api.main:app --port 8000
    streamlit run src/maintidoc/ui/streamlit_app.py --server.port 8501
    pip install playwright            # utilise Microsoft Edge installé (channel="msedge")
    python docs/rapport/prendre_captures.py

Sorties : docs/rapport/captures/{recherche_texte,recherche_photo,acces_refuse}.png
"""

from __future__ import annotations

from pathlib import Path

from playwright.sync_api import Page, sync_playwright

ROOT = Path(__file__).resolve().parents[2]
OUT = ROOT / "docs" / "rapport" / "captures"
UI = "http://localhost:8501"
LONG = 240_000  # ms : Qdrant embarqué sur CPU


def login(page: Page, user: str) -> None:
    page.goto(UI)
    page.get_by_label("Identifiant").fill(user)
    page.get_by_label("Mot de passe").fill("demo")
    page.get_by_role("button", name="Se connecter").click()
    page.get_by_text("Recherche multimodale").wait_for(timeout=LONG)


def search(page: Page, question: str, photo: Path | None = None) -> None:
    page.get_by_label("Question").fill(question)
    if photo:
        page.locator("input[type=file]").set_input_files(str(photo))
        page.wait_for_timeout(1500)
    page.get_by_role("button", name="Rechercher").click()
    page.get_by_text("résultats ·").wait_for(timeout=LONG)
    attendre_fin_rendu(page)


def attendre_fin_rendu(page: Page) -> None:
    """Attend que Streamlit ait fini de s'exécuter (indicateur « Running/Stop » masqué) et les miniatures."""
    page.wait_for_timeout(1500)
    page.locator("[data-testid='stStatusWidget']").wait_for(state="hidden", timeout=LONG)
    page.wait_for_load_state("networkidle")
    page.wait_for_timeout(2500)


def main() -> None:
    OUT.mkdir(parents=True, exist_ok=True)
    with sync_playwright() as p:
        browser = p.chromium.launch(channel="msedge")
        context = browser.new_context(viewport={"width": 1400, "height": 1500}, locale="fr-FR")

        page = context.new_page()
        login(page, "tech_vent")
        search(page, "Comment retirer et remplacer le filtre à air de l'Astral 150 ?")
        page.screenshot(path=str(OUT / "recherche_texte.png"), full_page=True)

        page = context.new_page()
        login(page, "tech_vent")
        search(page, "À quoi correspond la zone numérotée 6 sur cet écran ?", ROOT / "eval" / "photos" / "q16.jpg")
        page.screenshot(path=str(OUT / "recherche_photo.png"), full_page=True)

        context = browser.new_context(viewport={"width": 1400, "height": 1500}, locale="fr-FR")
        page = context.new_page()
        login(page, "tech_monit")
        search(page, "Que signifie l'erreur système 140 sur l'Astral 150 ?")
        page.get_by_label("document_id").fill("02_fiche_symptomes_erreur_140_028")
        page.get_by_role("button", name="Ouvrir").click()
        page.get_by_text("Accès refusé (403)").wait_for(timeout=60_000)
        page.get_by_text("Accès refusé (403)").scroll_into_view_if_needed()
        page.wait_for_timeout(1000)
        page.screenshot(path=str(OUT / "acces_refuse.png"), full_page=True)
        browser.close()
    print("captures :", *sorted(OUT.glob("*.png")), sep="\n  ")


if __name__ == "__main__":
    main()
