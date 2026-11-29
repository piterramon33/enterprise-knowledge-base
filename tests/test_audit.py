"""Who asked what, which documents were used - and that the record holds up."""

from __future__ import annotations

import pytest
from fastapi.testclient import TestClient
from sqlalchemy import delete, update

from entkb.api import create_app
from entkb.audit import SYSTEM_CHAIN
from entkb.db import AuditEvent

from conftest import doc_id, user_id


def test_every_answer_is_recorded_with_its_sources(api, client, kb):
    salary = doc_id(kb, "acme", "salary-bands-2026")
    response = api.ask("frank@acme.example", "What is the salary band for a senior engineer?")
    request_id = response.headers["x-request-id"]
    assert response.json()["request_id"] == request_id

    (event,) = kb.audit.by_request(request_id)
    assert event.action == "ask" and event.outcome == "answered"
    assert event.actor_email == "frank@acme.example" and event.chain == "acme"
    assert event.actor_groups == ["all-staff", "finance", "finance-leads", "managers"]
    assert event.query == "What is the salary band for a senior engineer?"
    retrieved = {row["doc_id"] for row in event.retrieved}
    assert salary in retrieved
    assert event.used_doc_ids and set(event.used_doc_ids) <= retrieved
    assert set(event.used_doc_ids) == {c["doc_id"] for c in response.json()["citations"]}
    assert event.latency_ms > 0


def test_questions_with_no_accessible_answer_are_recorded_too(api, kb):
    response = api.ask("nora@acme.example", "What is the offer price for Project Falcon?")
    (event,) = kb.audit.by_request(response.headers["x-request-id"])
    assert event.outcome == "no_results" and event.retrieved == [] and event.used_doc_ids == []
    assert event.actor_email == "nora@acme.example"


def test_rejected_requests_are_recorded(client, kb):
    missing = client.post("/ask", json={"question": "anything"})
    forged = client.post("/ask", json={"question": "anything"},
                         headers={"Authorization": "Bearer not-a-token"})
    bad_login = client.post("/auth/token", data={"username": "alice@acme.example", "password": "x"})
    for response, action, reason in (
        (missing, "auth.rejected", "missing_token"),
        (forged, "auth.rejected", "token_invalid:DecodeError"),
        (bad_login, "auth.login", None),
    ):
        assert response.status_code == 401
        (event,) = kb.audit.by_request(response.headers["x-request-id"])
        assert event.action == action and event.outcome == "denied"
        if reason:
            assert event.detail["reason"] == reason and event.chain == SYSTEM_CHAIN
            assert "not-a-token" not in str(event.detail)  # tokens are never logged


def test_failures_while_answering_are_recorded(api, kb, monkeypatch):
    class Broken:
        name = "broken"

        def answer(self, question, chunks):
            raise RuntimeError("model backend exploded")

    monkeypatch.setattr(kb, "answerer", Broken())
    headers = api.headers("alice@acme.example")
    with TestClient(create_app(kb), raise_server_exceptions=False) as tolerant:
        response = tolerant.post("/ask", json={"question": "paid time off"}, headers=headers)
    assert response.status_code == 500 and "exploded" not in response.text
    event = kb.audit.events("acme", action="ask", limit=1)[0]
    assert event.outcome == "error" and event.detail == {"error": "RuntimeError"}
    assert event.query == "paid time off"


def test_no_answer_is_returned_if_it_cannot_be_recorded(api, kb, monkeypatch):
    headers = api.headers("alice@acme.example")

    def disk_full(**kwargs):
        raise OSError("audit store unavailable")

    monkeypatch.setattr(kb.audit, "record", disk_full)
    with TestClient(create_app(kb), raise_server_exceptions=False) as tolerant:
        response = tolerant.post("/ask", json={"question": "paid time off"}, headers=headers)
    assert response.status_code == 500 and "25 days" not in response.text


def test_permission_and_membership_changes_are_recorded(api, client, kb):
    admin = api.headers("ivan@acme.example")
    salary = doc_id(kb, "acme", "salary-bands-2026")
    hana = user_id(kb, "hana@acme.example")
    client.put(f"/documents/{salary}/acl", json={"allowed_groups": ["executives"]}, headers=admin)
    client.put(f"/users/{hana}/groups", json={"groups": ["all-staff"]}, headers=admin)

    acl = kb.audit.events("acme", action="document.acl_changed", limit=1)[0]
    assert acl.actor_email == "ivan@acme.example"
    assert acl.detail == {"doc_id": salary, "before": ["finance-leads", "hr-managers"],
                          "after": ["executives"]}
    groups = kb.audit.events("acme", action="user.groups_changed", limit=1)[0]
    assert groups.detail["user_id"] == hana and groups.detail["after"] == ["all-staff"]
    assert groups.detail["before"] == ["all-staff", "hr", "hr-managers", "managers"]


def test_audit_endpoint_is_admin_only_and_tenant_scoped(api, client):
    api.ask("alice@acme.example", "paid time off")
    assert client.get("/audit", headers=api.headers("alice@acme.example")).status_code == 403
    acme = client.get("/audit", headers=api.headers("ivan@acme.example")).json()
    globex = client.get("/audit", headers=api.headers("greg@globex.example")).json()
    assert any(row["actor_email"] == "alice@acme.example" for row in acme)
    # Globex's log holds its own logins and the seeding of its documents (no actor)
    assert globex and all(row["actor_email"] in ("", "greg@globex.example") for row in globex)
    assert "acme" not in str(globex)


@pytest.mark.parametrize("tamper", ["edit", "delete"])
def test_tampering_with_the_log_is_detected(api, client, kb, tamper):
    for question in ("paid time off", "expense limit", "on-call"):
        api.ask("eric@acme.example", question)
    admin = api.headers("ivan@acme.example")
    assert client.get("/audit/verify", headers=admin).json()["ok"] is True

    victim = kb.audit.events("acme", action="ask", limit=2)[1]  # not the newest row
    with kb.sessions.begin() as session:
        if tamper == "edit":
            session.execute(update(AuditEvent).where(AuditEvent.id == victim.id)
                            .values(query="something innocent"))
        else:
            session.execute(delete(AuditEvent).where(AuditEvent.id == victim.id))

    check = kb.audit.verify("acme")
    assert check.ok is False
    assert check.first_bad_id >= victim.id
    assert kb.audit.verify("globex").ok is True  # chains are independent per tenant
