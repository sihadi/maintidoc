import pytest
from fastapi.testclient import TestClient

from maintidoc.api import main as api
from maintidoc.schemas import AssistantResponse


@pytest.fixture
def client(monkeypatch):
    class StubService:
        vlm = type("V", (), {"name": "stub"})()

        def ask(self, user, question, image):
            return AssistantResponse(status="answered", answer=f"ok {user.username}")

    monkeypatch.setattr(api, "_state", {"service": StubService(), "index_job": {"running": False, "last": None,
                                                                                "progress": None}})
    monkeypatch.setattr("maintidoc.indexation.index.VectorIndex.is_ready", lambda self: True)
    return TestClient(api.app)


def login(client, username):
    response = client.post("/auth/login", json={"username": username, "password": "demo"})
    assert response.status_code == 200
    return {"Authorization": f"Bearer {response.json()['access_token']}"}


def test_authentication_required(client):
    assert client.post("/ask", data={"question": "test"}).status_code == 401
    assert client.post("/auth/login", json={"username": "tech_vent", "password": "x"}).status_code == 401


def test_ask_with_token(client):
    response = client.post("/ask", data={"question": "Que signifie ce voyant ?"}, headers=login(client, "tech_vent"))
    assert response.status_code == 200 and response.json()["answer"] == "ok tech_vent"


def test_document_access_control_on_display(client):
    vent, monit = login(client, "tech_vent"), login(client, "tech_monit")
    assert client.get("/documents/syn_proc_filtre_ventilation_v1", headers=vent).status_code == 200
    assert client.get("/documents/syn_proc_filtre_ventilation_v1", headers=monit).status_code == 403
    assert client.get("/documents/syn_historique_interventions_astral", headers=vent).status_code == 403


def test_element_image_access_control(client, monkeypatch):
    from maintidoc.schemas import Element

    element = Element(element_id="doc:p1:fig0", document_id="doc", element_type="figure", page=1,
                      asset_key="doc/p1_fig0.png", groupes=["techniciens_ventilation"])
    monkeypatch.setattr("maintidoc.indexation.index.VectorIndex.get_element", lambda self, eid: element)
    monkeypatch.setattr("maintidoc.storage.LocalAssetStore.get", lambda self, key: b"\x89PNG")
    assert client.get("/elements/doc:p1:fig0/image", headers=login(client, "tech_vent")).status_code == 200
    assert client.get("/elements/doc:p1:fig0/image", headers=login(client, "tech_monit")).status_code == 403


def test_index_reserved_to_managers(client):
    assert client.post("/index", headers=login(client, "tech_vent")).status_code == 403


def test_rejects_non_image_upload(client):
    response = client.post("/ask", data={"question": "test question"}, headers=login(client, "tech_vent"),
                           files={"image": ("x.txt", b"hello", "text/plain")})
    assert response.status_code == 415


def test_quota(client, monkeypatch):
    monkeypatch.setattr(api, "_limiter", api.RateLimiter(2))
    headers = login(client, "tech_vent")
    codes = [client.post("/ask", data={"question": "test question"}, headers=headers).status_code for _ in range(3)]
    assert codes == [200, 200, 429]
