"""Tests automatiques du contrôle d'accès (livrable 2, §2.4).

Ils démontrent qu'un utilisateur ne voit JAMAIS un document d'un autre groupe, même lorsque sa
question le cible directement (titre, vocabulaire exact, photo), quelle que soit la configuration
de recherche, et que l'ouverture d'une page ou d'une image hors périmètre est refusée (403).

Corpus de test : 3 documents synthétiques réellement extraits et indexés (encodeurs factices) :
  * syn_proc_filtre_ventilation_v1           → techniciens_ventilation ; responsables
  * syn_fiche_controle_capteur_spo2_radical7 → techniciens_monitoring ; responsables
  * syn_historique_interventions_astral      → responsables uniquement
"""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient

from maintidoc.acces import get_user, load_users
from maintidoc.config import get_settings
from maintidoc.indexation import pipeline
from maintidoc.indexation.index import VectorIndex
from maintidoc.recherche.recherche import CONFIGURATIONS, MoteurRecherche
from maintidoc.schemas import User

VENT = "documents/famille_1/synthetique/SYN_proc_filtre_ventilation_v1.pdf"
MONIT = "documents/famille_2/synthetique/SYN_fiche_controle_capteur_SpO2_Radical7.pdf"
RESP = "documents/famille_1/synthetique/SYN_historique_interventions_ASTRAL-150-01.pdf"
PHOTO_VENT = "images/famille_1/astral/images.jpg"  # photo réelle d'un Astral (groupe ventilation)
DOC_VENT, DOC_MONIT, DOC_RESP = ("syn_proc_filtre_ventilation_v1", "syn_fiche_controle_capteur_spo2_radical7",
                                 "syn_historique_interventions_astral")

# Questions qui ciblent DIRECTEMENT un document précis (titre et vocabulaire exacts du document).
CIBLES = {
    DOC_VENT: "procédure de remplacement du filtre d'entrée d'air du Trilogy Evo",
    DOC_MONIT: "fiche de contrôle du capteur SpO2 du Masimo Radical-7",
    DOC_RESP: "historique des interventions de l'Astral 150 ASTRAL-150-01",
}


@pytest.fixture
def moteur(fake_text_encoder, fake_clip, monkeypatch):
    monkeypatch.setattr(pipeline, "get_text_encoder", lambda: fake_text_encoder)
    monkeypatch.setattr(pipeline, "get_clip_encoder", lambda: fake_clip)
    get_settings().transcribe_videos = False
    corpus = get_settings().corpus_dir
    summary = pipeline.Indexer().run([corpus / VENT, corpus / MONIT, corpus / RESP, corpus / PHOTO_VENT])
    assert summary["errors"] == []
    return MoteurRecherche(VectorIndex(), fake_text_encoder, fake_clip, reranker=None)


def _visuel_ventilation(index: VectorIndex):
    """Élément visuel (photo Astral) lu directement dans la collection d'images."""
    points, _ = index.client.scroll(index.image_collection, limit=50, with_payload=True)
    from maintidoc.schemas import Element

    return next(Element(**p.payload) for p in points if "techniciens_ventilation" in p.payload["groupes"])


def _docs(reponse) -> set[str]:
    return {r.document_id for r in reponse.resultats}


def test_au_moins_deux_utilisateurs_fictifs_de_groupes_differents():
    users = load_users()
    groupes = {name: frozenset(rec["groups"]) for name, rec in users.items()}
    assert len(users) >= 2 and len(set(groupes.values())) >= 2
    assert "techniciens_monitoring" not in groupes["tech_vent"]
    assert "techniciens_ventilation" not in groupes["tech_monit"]


@pytest.mark.parametrize("configuration", CONFIGURATIONS)
def test_question_ciblant_un_document_d_un_autre_groupe_ne_le_renvoie_jamais(moteur, configuration):
    """Test 1 : chaque technicien cible le document de l'autre famille et celui des responsables."""
    vent, monit = get_user("tech_vent"), get_user("tech_monit")
    for user, interdits in ((vent, {DOC_MONIT, DOC_RESP}), (monit, {DOC_VENT, DOC_RESP})):
        for question in CIBLES.values():
            reponse = moteur.rechercher(question, user, configuration=configuration, top_k=10)
            assert not _docs(reponse) & interdits, f"{user.username} voit {_docs(reponse) & interdits}"
            for resultat in reponse.resultats:
                element = moteur.index.get_element(resultat.element_id)
                assert set(user.groups) & set(element.groupes)


def test_le_document_autorise_reste_trouvable(moteur):
    """Contrôle positif : le filtre n'empêche pas de trouver ses propres documents."""
    assert DOC_VENT in _docs(moteur.rechercher(CIBLES[DOC_VENT], get_user("tech_vent")))
    assert DOC_MONIT in _docs(moteur.rechercher(CIBLES[DOC_MONIT], get_user("tech_monit")))
    assert DOC_RESP in _docs(moteur.rechercher(CIBLES[DOC_RESP], get_user("resp_maint"), top_k=10))


def test_le_filtre_est_applique_dans_la_requete_qdrant_avant_la_recherche(moteur, monkeypatch):
    """Test 2 : chaque requête vectorielle part avec le filtre de groupes (pas de filtrage a posteriori)."""
    client = moteur.index.client
    original, filtres = client.query_points, []

    def espion(collection, **kwargs):
        filtres.append(kwargs.get("query_filter"))
        return original(collection, **kwargs)

    monkeypatch.setattr(client, "query_points", espion)
    moteur.rechercher("filtre", get_user("tech_monit"), photo=b"fausse-photo", configuration="texte_images")
    assert len(filtres) == 3  # texte, visuel, photo
    for flt in filtres:
        condition = flt.must[0]
        assert condition.key == "groupes" and set(condition.match.any) == {"techniciens_monitoring"}


def test_une_photo_ne_contourne_pas_le_filtre(moteur):
    """Test 3 : la photo exacte d'une figure d'un document interdit ne le fait pas remonter."""
    from maintidoc.storage import get_asset_store

    visuel = _visuel_ventilation(moteur.index)
    photo = get_asset_store().get(visuel.asset_key)  # l'image exacte d'un élément interdit
    reponse = moteur.rechercher("que montre cette image ?", get_user("tech_monit"), photo=photo, top_k=10)
    assert not _docs(reponse) & {visuel.document_id, DOC_VENT, DOC_RESP}
    # contrôle positif : le technicien ventilation retrouve bien cette photo
    assert visuel.document_id in _docs(moteur.rechercher("que montre cette image ?", get_user("tech_vent"),
                                                         photo=photo, top_k=10))


def test_utilisateur_sans_groupe_refuse():
    sans_groupe = User(username="inconnu", display_name="x", role="technicien", groups=[])
    with pytest.raises(PermissionError):
        VectorIndex.build_filter(sans_groupe.groups)


# ----------------------------------------------------------------------------------------------
# Ouverture des pages et des images via l'API (contrôle revérifié à l'affichage)
# ----------------------------------------------------------------------------------------------


@pytest.fixture
def api_client(moteur, monkeypatch):
    from maintidoc.api import main as api
    from maintidoc.recherche import recherche

    monkeypatch.setattr(recherche, "_MOTEUR", moteur)
    return TestClient(api.app)


def _login(client, username):
    response = client.post("/auth/login", json={"username": username, "password": "demo"})
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_ouverture_de_page_refusee_hors_groupe(api_client):
    vent, monit = _login(api_client, "tech_vent"), _login(api_client, "tech_monit")
    ok = api_client.get(f"/documents/{DOC_VENT}/pages/1", headers=vent)
    assert ok.status_code == 200 and ok.content.startswith(b"\x89PNG")
    assert api_client.get(f"/documents/{DOC_VENT}/pages/1", headers=monit).status_code == 403
    assert api_client.get(f"/documents/{DOC_RESP}/pages/1", headers=vent).status_code == 403
    assert api_client.get(f"/documents/{DOC_VENT}", headers=monit).status_code == 403


def test_ouverture_d_image_refusee_hors_groupe(api_client):
    vent, monit = _login(api_client, "tech_vent"), _login(api_client, "tech_monit")
    visuel = _visuel_ventilation(VectorIndex())
    assert api_client.get(f"/elements/{visuel.element_id}/image", headers=vent).status_code == 200
    assert api_client.get(f"/elements/{visuel.element_id}/image", headers=monit).status_code == 403


def test_api_search_ne_renvoie_que_le_perimetre(api_client):
    reponse = api_client.post("/search", data={"question": CIBLES[DOC_VENT], "top_k": 10},
                              headers=_login(api_client, "tech_monit"))
    assert reponse.status_code == 200
    assert {r["document_id"] for r in reponse.json()["resultats"]} <= {DOC_MONIT}
    assert api_client.post("/search", data={"question": "filtre"}).status_code == 401
