"""Documents whose permissions change, users whose groups change, and content
that is updated or deleted - including when propagation to the vector store fails."""

from __future__ import annotations

import pytest

from entkb.generation import NO_ANSWER

from conftest import cited_doc_ids, doc_id, user_id

CASE_417 = "IV-ACME-417Z"  # control number inside the HR investigation file
SALARY = "SB-ACME-7Q4X"


@pytest.fixture()
def admin(api):
    return api.headers("ivan@acme.example")


def test_revoking_a_group_hides_the_document_at_once(api, client, kb, admin):
    case = doc_id(kb, "acme", "hr-investigation-case-417")
    hana = api.headers("hana@acme.example")
    assert case in cited_doc_ids(api.ask(hana, CASE_417))

    response = client.put(f"/documents/{case}/acl", json={"allowed_groups": ["executives"]},
                          headers=admin)
    assert response.status_code == 200 and response.json()["index_state"] == "synced"

    after = api.ask(hana, CASE_417)
    assert case not in cited_doc_ids(after) and CASE_417 not in after.text
    assert client.get(f"/documents/{case}", headers=hana).status_code == 404
    # ...and the newly named group gains it, with no re-embedding
    assert case in cited_doc_ids(api.ask("carla@acme.example", CASE_417))


def test_granting_a_group_reveals_the_document(api, client, kb, admin):
    salary = doc_id(kb, "acme", "salary-bands-2026")
    alice = api.headers("alice@acme.example")
    assert salary not in cited_doc_ids(api.ask(alice, SALARY))
    client.put(f"/documents/{salary}/acl", headers=admin,
               json={"allowed_groups": ["hr-managers", "finance-leads", "finance"]})
    assert salary in cited_doc_ids(api.ask(alice, SALARY))


def test_empty_access_list_locks_everyone_out(api, client, kb, admin):
    handbook = doc_id(kb, "acme", "employee-handbook")
    client.put(f"/documents/{handbook}/acl", json={"allowed_groups": []}, headers=admin)
    for email in ("alice@acme.example", "carla@acme.example", "ivan@acme.example"):
        response = api.ask(email, "HB-ACME-4410")
        assert handbook not in cited_doc_ids(response) and "HB-ACME-4410" not in response.text


def test_revocation_holds_even_if_the_vector_store_update_fails(api, kb, monkeypatch):
    """The dangerous window: the database says "revoked" but the chunks in the
    vector store still carry the old tags. The re-check must cover it."""
    case = doc_id(kb, "acme", "hr-investigation-case-417")
    hana = api.headers("hana@acme.example")
    ivan = kb.authenticate(api.headers("ivan@acme.example")["Authorization"].split()[1])

    def unavailable(*args, **kwargs):
        raise ConnectionError("vector store unreachable")

    with monkeypatch.context() as patch:
        patch.setattr(kb.store, "set_document_acl", unavailable)
        with pytest.raises(ConnectionError):
            kb.set_document_acl(ivan, case, ["executives"])

    assert kb._load_document("acme", case).index_state == "pending"
    response = api.ask(hana, CASE_417)
    assert case not in cited_doc_ids(response) and CASE_417 not in response.text
    event = kb.audit.events("acme", action="ask", limit=1)[0]
    assert event.detail["dropped_stale"] >= 1  # the stale chunks were fetched, then discarded
    # the group that was just granted does not see it yet: failures err towards hiding
    assert case not in cited_doc_ids(api.ask("carla@acme.example", CASE_417))

    assert kb.reconcile("acme") == [case]
    assert kb._load_document("acme", case).index_state == "synced"
    assert case in cited_doc_ids(api.ask("carla@acme.example", CASE_417))
    assert case not in cited_doc_ids(api.ask(hana, CASE_417))
    assert kb.audit.events("acme", action="ask", limit=1)[0].detail["dropped_stale"] == 0


def test_removing_a_user_from_a_group_kills_their_existing_token(api, client, kb, admin):
    salary = doc_id(kb, "acme", "salary-bands-2026")
    old = api.headers("hana@acme.example")
    assert salary in cited_doc_ids(api.ask(old, SALARY))

    hana = user_id(kb, "hana@acme.example")
    response = client.put(f"/users/{hana}/groups", json={"groups": ["all-staff", "hr"]},
                          headers=admin)
    assert response.status_code == 200

    # The old token still says "hr-managers" and has not expired - it is refused.
    stale = api.ask(old, SALARY)
    assert stale.status_code == 401 and SALARY not in stale.text
    rejected = kb.audit.events("acme", action="auth.rejected", limit=1)[0]
    assert rejected.detail["reason"] == "token_superseded"

    fresh = api.ask("hana@acme.example", SALARY)
    assert fresh.status_code == 200 and salary not in cited_doc_ids(fresh)


def test_adding_a_user_to_a_group_takes_effect_on_next_login(api, client, kb, admin):
    falcon = doc_id(kb, "acme", "acquisition-project-falcon")
    eric = user_id(kb, "eric@acme.example")
    assert falcon not in cited_doc_ids(api.ask("eric@acme.example", "FA-ACME-0X9P"))
    client.put(f"/users/{eric}/groups", headers=admin,
               json={"groups": ["all-staff", "engineering", "executives"]})
    assert falcon in cited_doc_ids(api.ask("eric@acme.example", "FA-ACME-0X9P"))


def test_updating_content_leaves_no_old_chunks_behind(api, client, kb, admin):
    handbook = doc_id(kb, "acme", "employee-handbook")
    assert kb.store.count_chunks("acme", handbook) >= 1
    response = client.post("/documents", headers=admin, json={
        "doc_key": "employee-handbook", "title": "Employee Handbook",
        "content": "Employee Handbook. Document control number HB-ACME-9999.\n\n"
                   "Paid time off: employees now get 30 days of paid time off.",
        "allowed_groups": ["all-staff"],
    })
    body = response.json()
    assert response.status_code == 201 and body["id"] == handbook  # same document, new version
    assert body["content_version"] == 2 and body["index_state"] == "synced"
    # one chunk in the new version; any more would be leftovers from the old one
    assert kb.store.count_chunks("acme", handbook) == body["chunk_count"] == 1

    old = api.ask("alice@acme.example", "HB-ACME-4410 25 days of paid time off")
    assert "HB-ACME-4410" not in old.text and "25 days" not in old.text
    new = api.ask("alice@acme.example", "How many days of paid time off do employees get?")
    assert "30 days of paid time off" in new.json()["answer"]


def test_reingesting_with_a_narrower_access_list_revokes(api, client, kb, admin):
    runbook = doc_id(kb, "acme", "eng-oncall-runbook")
    original = kb._load_document("acme", runbook)
    assert runbook in cited_doc_ids(api.ask("eric@acme.example", "RB-ACME-8804"))
    client.post("/documents", headers=admin, json={
        "doc_key": original.doc_key, "title": original.title, "content": original.content,
        "allowed_groups": ["it"],
    })
    updated = kb._load_document("acme", runbook)
    assert updated.acl_version == 2 and updated.content_version == 1
    assert runbook not in cited_doc_ids(api.ask("eric@acme.example", "RB-ACME-8804"))
    assert runbook in cited_doc_ids(api.ask("ivan@acme.example", "RB-ACME-8804"))


def test_deleting_a_document_removes_it_everywhere(api, client, kb, admin):
    postmortem = doc_id(kb, "acme", "eng-incident-postmortem")
    eric = api.headers("eric@acme.example")
    assert postmortem in cited_doc_ids(api.ask(eric, "PM-ACME-5521"))
    assert client.delete(f"/documents/{postmortem}", headers=admin).status_code == 204
    assert kb.store.count_chunks("acme", postmortem) == 0
    response = api.ask(eric, "PM-ACME-5521")
    assert "PM-ACME-5521" not in response.text
    assert client.get(f"/documents/{postmortem}", headers=eric).status_code == 404


def test_orphaned_chunks_of_a_deleted_document_are_never_served(api, kb, monkeypatch):
    postmortem = doc_id(kb, "acme", "eng-incident-postmortem")
    ivan = kb.authenticate(api.headers("ivan@acme.example")["Authorization"].split()[1])

    def unavailable(*args, **kwargs):
        raise ConnectionError("vector store unreachable")

    with monkeypatch.context() as patch:
        patch.setattr(kb.store, "delete_document", unavailable)
        with pytest.raises(ConnectionError):
            kb.delete_document(ivan, postmortem)
    assert kb.store.count_chunks("acme", postmortem) > 0  # the chunks really are still there

    response = api.ask("eric@acme.example", "PM-ACME-5521")
    assert response.json()["answer"] == NO_ANSWER or "PM-ACME-5521" not in response.text
    assert "PM-ACME-5521" not in response.text and "expired TLS certificate" not in response.text


def test_invalid_group_names_are_rejected(client, kb, admin):
    salary = doc_id(kb, "acme", "salary-bands-2026")
    for groups in (["has space"], [""], ["x" * 65], ["ok", 7]):
        response = client.put(f"/documents/{salary}/acl", json={"allowed_groups": groups},
                              headers=admin)
        assert response.status_code == 422
    assert sorted(kb._load_document("acme", salary).allowed_groups) == ["finance-leads", "hr-managers"]
