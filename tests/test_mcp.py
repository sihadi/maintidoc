import pytest

from maintidoc.mcp_server.client import MCPToolError, call_tool
from maintidoc.mcp_server.server import get_store
from maintidoc.schemas import TicketDraft
from maintidoc.security import get_user, issue_approval_token, issue_user_token

ASTRAL = "ASTRAL-100-150-01"
DRAFT = TicketDraft(equipment_id=ASTRAL, title="Batterie externe à remplacer",
                    description="Autonomie insuffisante au test, cf. procédure batterie p.1.")


def token(username):
    return issue_user_token(get_user(username))


def test_history_and_open_tickets():
    history = call_tool("get_equipment_history", {"equipment_id": ASTRAL, "user_token": token("tech_vent")})
    assert history["interventions"][0]["ticket_id"] == "T-1090"
    opened = call_tool("get_open_tickets", {"equipment_id": ASTRAL, "user_token": token("tech_vent")})
    assert [t["ticket_id"] for t in opened["open_tickets"]] == ["T-1068"]


@pytest.mark.parametrize("args", [
    {"equipment_id": ASTRAL, "user_token": "invalide"},
    {"equipment_id": "RADICAL7-01", "user_token": None},  # remplacé ci-dessous par tech_vent
    {"equipment_id": "INCONNU-01", "user_token": None},
])
def test_server_side_authorization(args):
    args = {**args, "user_token": args["user_token"] or token("tech_vent")}
    with pytest.raises(MCPToolError):
        call_tool("get_equipment_history", args)


def test_no_creation_without_valid_approval():
    base = {**DRAFT.model_dump(), "user_token": token("tech_vent")}
    with pytest.raises(MCPToolError, match="approbation"):
        call_tool("create_ticket", {**base, "approval_token": "faux"})
    # jeton émis pour un autre utilisateur
    other = issue_approval_token(get_user("resp_maint"), DRAFT)
    with pytest.raises(MCPToolError):
        call_tool("create_ticket", {**base, "approval_token": other})
    assert not [t for t in get_store().history(ASTRAL) if t["title"] == DRAFT.title]


def test_modified_content_requires_new_approval_and_duplicates_prevented():
    approval = issue_approval_token(get_user("tech_vent"), DRAFT)
    base = {**DRAFT.model_dump(), "user_token": token("tech_vent"), "approval_token": approval}
    with pytest.raises(MCPToolError):
        call_tool("create_ticket", {**base, "title": "Batterie externe à remplacer d'urgence"})
    first = call_tool("create_ticket", base)
    second = call_tool("create_ticket", base)
    assert first["duplicate"] is False and second["duplicate"] is True
    assert first["ticket_id"] == second["ticket_id"]
    assert sum(t["title"] == DRAFT.title for t in get_store().history(ASTRAL)) == 1
    outcomes = [a["outcome"] for a in get_store().audit_log()]
    assert any(o.startswith("créé") for o in outcomes) and any(o.startswith("doublon") for o in outcomes)
